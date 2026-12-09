"""Azure Speech text-to-speech through Pipecat's official service."""

import asyncio
import io
import wave

import numpy as np
from loguru import logger
from starlette.websockets import WebSocketDisconnect, WebSocketDisconnected

import azure.cognitiveservices.speech as speechsdk
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.azure.tts import AzureTTSService
from pipecat.transcriptions.language import Language

from app.config import Settings

class AudioCollector(FrameProcessor):
    """Collect generated PCM frames from the Pipecat TTS pipeline."""

    def __init__(self) -> None:
        super().__init__(name="AzureSpeechAudioCollector")
        self.audio = bytearray()
        self.errors: list[str] = []

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, TTSAudioRawFrame):
                self.audio.extend(frame.audio)
            elif isinstance(frame, ErrorFrame):
                self.errors.append(frame.error)
        await self.push_frame(frame, direction)


class PersistentAzureTTS:

    def __init__(self, settings: Settings):
        self.settings = settings

        self.tts = None
        self.collector = None
        self.pipeline = None
        self.task = None
        self.runner = None
        self.runner_task = None

        self.started = asyncio.Event()
        self.lock = asyncio.Lock()

        self.closed = False
        self.failed = False

    async def start(self):
        """Initialize and start the pipeline once."""

        self.tts = AzureTTSService(
            api_key=self.settings.azure_speech_key,
            region=self.settings.azure_speech_region,
            settings=AzureTTSService.Settings(
                voice=self.settings.azure_speech_voice,
                language=Language.HI_IN,
            ),
        )

        self.collector = AudioCollector()

        self.pipeline = Pipeline([
            self.tts,
            self.collector,
        ])

        self.task = PipelineTask(
            self.pipeline,
            params=PipelineParams(
                audio_out_sample_rate=24000,
                enable_metrics=False,
                enable_usage_metrics=False,
            ),
            enable_rtvi=False,
            enable_turn_tracking=False,
            idle_timeout_secs=None,
        )

        self.runner = PipelineRunner(
            handle_sigint=False,
            handle_sigterm=False,
        )

        @self.task.event_handler("on_pipeline_started")
        async def on_pipeline_started(_task, _frame):
            self.started.set()

        self.runner_task = asyncio.create_task(
            self.runner.run(self.task)
        )

        try:
            await asyncio.wait_for(
                self.started.wait(),
                timeout=10,
            )
            print("[TTS] Persistent pipeline started")

        except Exception:
            await self.close()
            raise

    async def synthesize(self, text: str) -> bytes:
        """Generate speech using the existing pipeline."""

        if self.closed or self.failed:
            raise RuntimeError("Persistent TTS pipeline is unavailable")

        async with self.lock:

            self.collector.reset()

            try:
                await self.task.queue_frames([
                    TTSSpeakFrame(text)
                ])

                await asyncio.wait_for(
                    self.collector.finished.wait(),
                    timeout=40,
                )

                if self.collector.errors:
                    raise RuntimeError(
                        self.collector.errors[0]
                    )

                if not self.collector.audio:
                    raise RuntimeError(
                        "Azure TTS returned no audio frames"
                    )

                wav_buffer = io.BytesIO()

                with wave.open(wav_buffer, "wb") as audio_file:
                    audio_file.setnchannels(1)
                    audio_file.setsampwidth(2)
                    audio_file.setframerate(24000)
                    audio_file.writeframes(
                        bytes(self.collector.audio)
                    )

                return wav_buffer.getvalue()

            except Exception:
                # Don't reuse a pipeline after an incomplete request.
                self.failed = True
                raise

    async def close(self):
        """Stop the persistent pipeline during application shutdown."""

        if self.closed:
            return

        self.closed = True

        if self.task and self.runner_task:
            if not self.runner_task.done():
                await self.task.cancel(
                    reason="Application shutting down"
                )

                try:
                    await asyncio.wait_for(
                        self.runner_task,
                        timeout=5,
                    )
                except Exception:
                    self.runner_task.cancel()
                    await asyncio.gather(
                        self.runner_task,
                        return_exceptions=True,
                    )

        print("[TTS] Persistent pipeline stopped")


async def transcribe_azure_speech(
    audio: bytes,
    settings: Settings,
) -> str:
    if not audio or len(audio) % 2:
        raise ValueError("Audio must contain non-empty, 16-bit PCM samples")

    input_samples = np.frombuffer(audio, dtype=np.int16).astype(np.int32)
    input_peak = int(np.max(np.abs(input_samples))) if input_samples.size else 0
    input_rms = float(np.sqrt(np.mean(np.square(input_samples)))) if input_samples.size else 0
    audio = trim_silence(audio)
    samples = np.frombuffer(audio, dtype=np.int16).astype(np.int32)
    peak = int(np.max(np.abs(samples))) if samples.size else 0
    rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0
    logger.debug(
        "STT audio received: duration={:.2f}s peak={} rms={:.1f}; "
        "after trim: duration={:.2f}s peak={} rms={:.1f}",
        len(input_samples) / 16000,
        input_peak,
        input_rms,
        len(samples) / 16000,
        peak,
        rms,
    )
    return await asyncio.to_thread(_recognize_azure_speech, audio, settings)


def _recognize_azure_speech(audio: bytes, settings: Settings) -> str:
    if settings.azure_speech_endpoint:
        speech_config = speechsdk.SpeechConfig(
            subscription=settings.azure_speech_key,
            endpoint=settings.azure_speech_endpoint,
        )
    else:
        speech_config = speechsdk.SpeechConfig(
            subscription=settings.azure_speech_key,
            region=settings.azure_speech_region,
        )
    speech_config.speech_recognition_language = Language.HI_IN.value

    stream_format = speechsdk.audio.AudioStreamFormat(
        samples_per_second=16000,
        bits_per_sample=16,
        channels=1,
    )
    audio_stream = speechsdk.audio.PushAudioInputStream(stream_format)
    audio_config = speechsdk.audio.AudioConfig(stream=audio_stream)
    recognizer = speechsdk.SpeechRecognizer(
        speech_config=speech_config,
        audio_config=audio_config,
    )
    recognition = recognizer.recognize_once_async()
    try:
        audio_stream.write(audio)
    finally:
        audio_stream.close()

    result = recognition.get()
    if result.reason == speechsdk.ResultReason.RecognizedSpeech:
        return result.text.strip()
    if result.reason == speechsdk.ResultReason.NoMatch:
        samples = np.frombuffer(audio, dtype=np.int16).astype(np.int32)
        peak = int(np.max(np.abs(samples))) if samples.size else 0
        rms = float(np.sqrt(np.mean(np.square(samples)))) if samples.size else 0
        logger.warning(
            "Azure Speech returned no match for audio "
            "(duration={:.2f}s, peak={}, rms={:.1f})",
            len(samples) / 16000,
            peak,
            rms,
        )
        return ""
    if result.reason == speechsdk.ResultReason.Canceled:
        details = result.cancellation_details
        message = details.error_details or str(details.reason)
        raise RuntimeError(f"Azure Speech STT recognition canceled: {message}")
    raise RuntimeError(f"Unexpected Azure Speech STT result: {result.reason}")


async def synthesize_azure_speech(text: str, settings: Settings) -> bytes:
    """Synthesize speech using the configured Azure Speech resource."""
    if settings.azure_speech_endpoint:
        return await asyncio.to_thread(_synthesize_with_endpoint, text, settings)

    return await _synthesize_with_pipecat(text, settings)


def _synthesize_with_endpoint(text: str, settings: Settings) -> bytes:
    speech_config = speechsdk.SpeechConfig(
        subscription=settings.azure_speech_key,
        endpoint=settings.azure_speech_endpoint,
    )
    speech_config.speech_synthesis_voice_name = settings.azure_speech_voice
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Audio16Khz128KBitRateMonoMp3
    )
    synthesizer = speechsdk.SpeechSynthesizer(
        speech_config=speech_config,
        audio_config=None,
    )
    result = synthesizer.speak_text_async(text).get()
    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return result.audio_data

    details = result.cancellation_details.error_details
    raise RuntimeError(f"Azure Speech TTS synthesis failed: {details or 'request canceled'}")


def _synthesize_endpoint_pcm(text: str, settings: Settings) -> bytes:
    speech_config = speechsdk.SpeechConfig(
        subscription=settings.azure_speech_key,
        endpoint=settings.azure_speech_endpoint,
    )
    speech_config.speech_synthesis_voice_name = settings.azure_speech_voice
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm
    )
    synthesizer = speechsdk.SpeechSynthesizer(
        speech_config=speech_config,
        audio_config=None,
    )
    result = synthesizer.speak_text_async(text).get()
    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return result.audio_data

    details = result.cancellation_details.error_details
    raise RuntimeError(f"Azure Speech TTS synthesis failed: {details or 'request canceled'}")


async def _synthesize_with_pipecat(text: str, settings: Settings) -> bytes:
    """Run one isolated Pipecat + Azure TTS pipeline and return WAV bytes."""
    tts = AzureTTSService(
        api_key=settings.azure_speech_key,
        region=settings.azure_speech_region,
        settings=AzureTTSService.Settings(
            voice=settings.azure_speech_voice,
            language=Language.HI_IN,
        ),
    )
    collector = AudioCollector()
    pipeline = Pipeline([tts, collector])
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_out_sample_rate=24000,
            enable_metrics=False,
            enable_usage_metrics=False,
        ),
        enable_rtvi=False,
        enable_turn_tracking=False,
        idle_timeout_secs=None,
    )
    runner = PipelineRunner(handle_sigint=False, handle_sigterm=False)
    started = asyncio.Event()

    @task.event_handler("on_pipeline_started")
    async def on_pipeline_started(_task, _frame) -> None:
        started.set()

    runner_task = asyncio.create_task(runner.run(task))
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        await task.queue_frames([TTSSpeakFrame(text), EndFrame()])
        await asyncio.wait_for(runner_task, timeout=40)
    except Exception:
        if not runner_task.done():
            await task.cancel(reason="Azure Speech TTS request failed")
            try:
                await asyncio.wait_for(runner_task, timeout=5)
            except Exception:
                runner_task.cancel()
        raise

    if collector.errors:
        raise RuntimeError(collector.errors[0])
    if not collector.audio:
        raise RuntimeError("Azure Speech TTS returned no audio frames")

    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(24000)
        audio_file.writeframes(bytes(collector.audio))
    return wav_buffer.getvalue()


def trim_silence(
    audio: bytes,
    threshold: int = 400,
    padding_ms: int = 1000,
) -> bytes:
    """
    Trim leading and trailing silence from mono 16-bit PCM audio.
    """

    samples = np.frombuffer(audio, dtype=np.int16)

    if len(samples) == 0:
        return audio

    # Find samples above the silence threshold
    active = np.where(np.abs(samples.astype(np.int32)) > threshold)[0]

    # Preserve original audio if no speech is detected
    if len(active) == 0:
        return audio

    sample_rate = 16000
    padding_samples = int(sample_rate * padding_ms / 1000)

    start = max(0, active[0] - padding_samples)
    end = min(len(samples), active[-1] + padding_samples + 1)

    trimmed = samples[start:end]

    return trimmed.tobytes()

tts_manager: PersistentAzureTTS | None = None


async def initialize_tts(settings: Settings) -> None:
    global tts_manager

    tts_manager = PersistentAzureTTS(settings)
    await tts_manager.start()


async def shutdown_tts() -> None:
    global tts_manager

    if tts_manager:
        await tts_manager.close()
        tts_manager = None


class WebSocketAudioCollector(FrameProcessor):
    """Collects TTS frames and forwards PCM chunks through an asyncio queue."""

    def __init__(self):
        super().__init__(name="WebSocketAudioCollector")
        self.audio_queue = asyncio.Queue()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)

        if direction == FrameDirection.DOWNSTREAM:

            if isinstance(frame, TTSAudioRawFrame):
                self.audio_queue.put_nowait(frame.audio)

            elif isinstance(frame, TTSStoppedFrame):
                self.audio_queue.put_nowait(None)

            elif isinstance(frame, ErrorFrame):
                self.audio_queue.put_nowait(
                    RuntimeError(str(frame.error))
                )
                self.audio_queue.put_nowait(None)

        await self.push_frame(frame, direction)


class StreamingAzureTTS:

    def __init__(self, settings):
        self.settings = settings
        self.endpoint_synthesis = bool(settings.azure_speech_endpoint)
        self.collector = None
        self.tts = None
        self.pipeline = None
        self.task = None
        self.runner = None
        self.runner_task = None
        self.started = asyncio.Event()
        self.lock = asyncio.Lock()
        self.generation = 0
        self.cancelled = False
        self.disconnected = False
        self.closed = False
        self.active_task = None
        if not self.endpoint_synthesis:
            self.collector = WebSocketAudioCollector()
            self.tts = self._create_tts()
            self.pipeline = Pipeline([self.tts, self.collector])
            self.task = PipelineTask(
                self.pipeline,
                params=PipelineParams(
                    audio_out_sample_rate=24000,
                    enable_metrics=False,
                    enable_usage_metrics=False,
                ),
                enable_rtvi=False,
                enable_turn_tracking=False,
                idle_timeout_secs=None,
            )
            self.runner = PipelineRunner(
                handle_sigint=False,
                handle_sigterm=False,
            )

   
    def _create_tts(self):
        if not self.settings.azure_speech_region:
            raise RuntimeError(
                "AZURE_SPEECH_REGION is required for streaming Azure TTS"
            )

        return AzureTTSService(
            api_key=self.settings.azure_speech_key,
            region=self.settings.azure_speech_region,
            settings=AzureTTSService.Settings(
                voice=self.settings.azure_speech_voice,
                language=Language.HI_IN,
            ),
            sample_rate=24000,
        )


    async def start(self):
        if self.endpoint_synthesis:
            return

        @self.task.event_handler("on_pipeline_started")
        async def on_pipeline_started(_task, _frame):
            self.started.set()

        self.runner_task = asyncio.create_task(
            self.runner.run(self.task)
        )

        await asyncio.wait_for(
            self.started.wait(),
            timeout=15,
        )

    async def cancel(self):
        """Cancel the current TTS generation without requiring a WebSocket close."""
        self.generation += 1
        self.cancelled = True

        active_task = self.active_task
        if active_task and not active_task.done():
            active_task.cancel()

        if self.task:
            try:
                await self.task.cancel(reason="TTS interrupted")
            except Exception:
                pass

    async def mark_disconnected(self):
        """Prevent all further sends after the client disconnects."""
        self.disconnected = True
        await self.cancel()

    def _is_generation_active(self, generation: int) -> bool:
        return (
            not self.closed
            and not self.disconnected
            and not self.cancelled
            and self.generation == generation
        )

    async def speak(self, text, websocket):

        if not text or not text.strip():
            return

        async with self.lock:
            self.active_task = asyncio.current_task()
            generation = self.generation + 1
            self.generation = generation
            self.cancelled = False
            if self.endpoint_synthesis:
                try:
                    audio = await asyncio.to_thread(
                        _synthesize_endpoint_pcm,
                        text.strip(),
                        self.settings,
                    )
                    for offset in range(0, len(audio), 8192):
                        if not self._is_generation_active(generation):
                            return
                        await websocket.send_bytes(audio[offset:offset + 8192])
                    if not self._is_generation_active(generation):
                        return
                    await websocket.send_json({"type": "done"})
                except (WebSocketDisconnect, WebSocketDisconnected):
                    await self.mark_disconnected()
                    return
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    if not self.disconnected:
                        try:
                            await websocket.send_json({
                                "type": "error",
                                "message": str(exc),
                            })
                        except (WebSocketDisconnect, WebSocketDisconnected):
                            await self.mark_disconnected()
                    raise
                return

            # Create a fresh queue for this response.
            self.collector.audio_queue = asyncio.Queue()
            audio_queue = self.collector.audio_queue

            await self.task.queue_frame(
                TTSSpeakFrame(text.strip())
            )

            try:
                while True:
                    if not self._is_generation_active(generation):
                        return

                    item = await asyncio.wait_for(
                        audio_queue.get(),
                        timeout=30,
                    )

                    if item is None:
                        break

                    if isinstance(item, Exception):
                        raise item

                    if not self._is_generation_active(generation):
                        return

                    await websocket.send_bytes(item)

                if self._is_generation_active(generation):
                    await websocket.send_json({"type": "done"})

            except (WebSocketDisconnect, WebSocketDisconnected):
                await self.mark_disconnected()
                return
            except asyncio.CancelledError:
                return
            except Exception as exc:
                if not self.disconnected:
                    try:
                        await websocket.send_json({
                            "type": "error",
                            "message": str(exc),
                        })
                    except (WebSocketDisconnect, WebSocketDisconnected):
                        await self.mark_disconnected()
                raise

    async def close(self):

        self.closed = True
        self.cancelled = True
        self.generation += 1

        if self.active_task and not self.active_task.done():
            self.active_task.cancel()

        if self.task and self.runner_task and not self.runner_task.done():

            await self.task.cancel(
                reason="WebSocket disconnected"
            )

            try:
                await asyncio.wait_for(
                    self.runner_task,
                    timeout=5,
                )
            except asyncio.TimeoutError:
                self.runner_task.cancel()
                await asyncio.gather(
                    self.runner_task,
                    return_exceptions=True,
                )
