"""Azure Speech text-to-speech through Pipecat's official service."""

import asyncio
import io
import wave

import numpy as np
from loguru import logger

import azure.cognitiveservices.speech as speechsdk
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    TTSStoppedFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.audio.vad_processor import VADProcessor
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
    audio = trim_silence(audio)
    if not audio or len(audio) % 2:
        raise ValueError("Audio must contain non-empty, 16-bit PCM samples")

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
    audio_stream = speechsdk.audio.PushAudioInputStream(
        stream_format=stream_format
    )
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
        logger.warning("Azure Speech did not recognize speech in the submitted audio")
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
    synthesizer = _create_endpoint_pcm_synthesizer(settings)
    result = synthesizer.speak_text_async(text).get()
    if result.reason == speechsdk.ResultReason.SynthesizingAudioCompleted:
        return result.audio_data

    details = result.cancellation_details.error_details
    raise RuntimeError(f"Azure Speech TTS synthesis failed: {details or 'request canceled'}")


def _create_endpoint_pcm_synthesizer(settings: Settings):
    speech_config = speechsdk.SpeechConfig(
        subscription=settings.azure_speech_key,
        endpoint=settings.azure_speech_endpoint,
    )
    speech_config.speech_synthesis_voice_name = settings.azure_speech_voice
    speech_config.set_speech_synthesis_output_format(
        speechsdk.SpeechSynthesisOutputFormat.Raw24Khz16BitMonoPcm
    )
    return speechsdk.SpeechSynthesizer(
        speech_config=speech_config,
        audio_config=None,
    )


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
        self.stopped_event = asyncio.Event()

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)

        if direction == FrameDirection.DOWNSTREAM:

            if isinstance(frame, TTSAudioRawFrame):
                self.audio_queue.put_nowait(frame.audio)

            elif isinstance(frame, TTSStoppedFrame):
                self.audio_queue.put_nowait(None)
                self.stopped_event.set()

            elif isinstance(frame, ErrorFrame):
                self.audio_queue.put_nowait(
                    RuntimeError(str(frame.error))
                )
                self.audio_queue.put_nowait(None)
                self.stopped_event.set()

        await self.push_frame(frame, direction)


class StreamingAzureTTS:

    def __init__(self, settings):
        self.settings = settings
        self.endpoint_synthesis = bool(settings.azure_speech_endpoint)
        self.endpoint_synthesizer = None
        self.synthesis_active = False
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
        self.closed = False
        if not self.endpoint_synthesis:
            self.collector = WebSocketAudioCollector()
            self.tts = self._create_tts()
            self.pipeline = Pipeline([self.tts, self.collector])
            self.task = PipelineTask(
                self.pipeline,
                params=PipelineParams(
                    allow_interruptions=True,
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

        tts = AzureTTSService(
            api_key=self.settings.azure_speech_key,
            region=self.settings.azure_speech_region,
            settings=AzureTTSService.Settings(
                voice=self.settings.azure_speech_voice,
                language=Language.HI_IN,
            ),
            sample_rate=24000,
        )

        handle_interruption = getattr(tts, "_handle_interruption", None)
        collector = getattr(self, "collector", None)
        if callable(handle_interruption) and collector is not None:
            async def handle_and_signal_interruption(frame, direction) -> None:
                await handle_interruption(frame, direction)
                collector.stopped_event.set()

            tts._handle_interruption = handle_and_signal_interruption
        return tts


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

    async def interrupt(self) -> None:
        """Stop active synthesis through Pipecat's interruption frame."""
        self.generation += 1
        self.cancelled = True
        endpoint_synthesizer = getattr(self, "endpoint_synthesizer", None)
        if endpoint_synthesizer is not None:
            try:
                stop_result = endpoint_synthesizer.stop_speaking_async()
                await asyncio.to_thread(stop_result.get)
            except Exception as error:
                logger.debug("Endpoint TTS stop returned {}", type(error).__name__)
        if self.task and self.runner_task and not self.runner_task.done():
            if self.synthesis_active:
                await self.task.queue_frame(InterruptionFrame())
                try:
                    await asyncio.wait_for(
                        self.collector.stopped_event.wait(),
                        timeout=5,
                    )
                except asyncio.TimeoutError as error:
                    raise RuntimeError(
                        "Pipecat TTS did not stop after an interruption"
                    ) from error
                self.synthesis_active = False

    def _generation_is_active(self, generation: int) -> bool:
        return not self.closed and not self.cancelled and generation == self.generation

    async def speak(self, text, websocket):

        if not text or not text.strip():
            return

        async with self.lock:
            self.generation += 1
            generation = self.generation
            self.cancelled = False

            if self.endpoint_synthesis:
                synthesizer = None
                try:
                    synthesizer = _create_endpoint_pcm_synthesizer(self.settings)
                    self.endpoint_synthesizer = synthesizer
                    result = synthesizer.speak_text_async(text.strip())
                    result = await asyncio.to_thread(result.get)
                    if not self._generation_is_active(generation):
                        return
                    if result.reason != speechsdk.ResultReason.SynthesizingAudioCompleted:
                        details = result.cancellation_details.error_details
                        raise RuntimeError(
                            f"Azure Speech TTS synthesis failed: {details or 'request canceled'}"
                        )
                    audio = result.audio_data
                    for offset in range(0, len(audio), 8192):
                        if not self._generation_is_active(generation):
                            return
                        await websocket.send_bytes(audio[offset:offset + 8192])
                    if self._generation_is_active(generation):
                        await websocket.send_json({"type": "done"})
                except asyncio.CancelledError:
                    return
                except Exception as exc:
                    if self._generation_is_active(generation):
                        await websocket.send_json({
                            "type": "error",
                            "message": str(exc),
                        })
                    raise
                finally:
                    if self.endpoint_synthesizer is synthesizer:
                        self.endpoint_synthesizer = None
                return

            # Create a fresh queue for this response.
            self.collector.audio_queue = asyncio.Queue()
            self.collector.stopped_event.clear()
            audio_queue = self.collector.audio_queue
            self.synthesis_active = True

            await self.task.queue_frame(
                TTSSpeakFrame(text.strip())
            )

            try:
                while True:
                    if not self._generation_is_active(generation):
                        return

                    item = await asyncio.wait_for(
                        audio_queue.get(),
                        timeout=30,
                    )

                    # TTS response completed.
                    if item is None:
                        self.synthesis_active = False
                        break

                    # Propagate TTS errors.
                    if isinstance(item, Exception):
                        raise item

                    if not self._generation_is_active(generation):
                        return

                    # Send raw PCM audio immediately.
                    await websocket.send_bytes(item)

                if self._generation_is_active(generation):
                    await websocket.send_json({"type": "done"})

            except asyncio.CancelledError:
                return

            except Exception as exc:
                self.synthesis_active = False
                if self._generation_is_active(generation):
                    try:
                        await websocket.send_json({
                            "type": "error",
                            "message": str(exc),
                        })
                    except Exception:
                        logger.debug("Unable to send TTS error to client")
                raise

    async def close(self):

        self.closed = True
        self.cancelled = True
        self.generation += 1

        endpoint_synthesizer = getattr(self, "endpoint_synthesizer", None)
        if endpoint_synthesizer is not None:
            try:
                stop_result = endpoint_synthesizer.stop_speaking_async()
                await asyncio.to_thread(stop_result.get)
            except Exception as error:
                logger.debug("Endpoint TTS close returned {}", type(error).__name__)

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


class VoiceActivityCollector(FrameProcessor):
    """Collect utterances and emit Pipecat VAD/interruption events."""

    PRE_ROLL_BYTES = int(16000 * 2 * 0.25)
    MAX_UTTERANCE_BYTES = 16000 * 2 * 20
    MIN_UTTERANCE_BYTES = int(16000 * 2 * 0.25)

    def __init__(self, events: asyncio.Queue) -> None:
        super().__init__(name="VoiceActivityCollector")
        self.events = events
        self.assistant_speaking = False
        self.in_speech = False
        self.pre_roll = bytearray()
        self.utterance = bytearray()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, InputAudioRawFrame):
                if self.in_speech:
                    remaining = self.MAX_UTTERANCE_BYTES - len(self.utterance)
                    if remaining > 0:
                        self.utterance.extend(frame.audio[:remaining])
                else:
                    self.pre_roll.extend(frame.audio)
                    if len(self.pre_roll) > self.PRE_ROLL_BYTES:
                        del self.pre_roll[:-self.PRE_ROLL_BYTES]
            elif isinstance(frame, VADUserStartedSpeakingFrame):
                if not self.in_speech:
                    self.in_speech = True
                    self.utterance = bytearray(self.pre_roll)
                    self.pre_roll.clear()
                    await self.events.put({"type": "speech_started"})
                    if self.assistant_speaking:
                        await self.events.put({"type": "interruption"})
            elif isinstance(frame, VADUserStoppedSpeakingFrame):
                if self.in_speech:
                    self.in_speech = False
                    utterance = bytes(self.utterance)
                    self.utterance.clear()
                    if len(utterance) >= self.MIN_UTTERANCE_BYTES:
                        await self.events.put({"type": "utterance", "audio": utterance})

        await self.push_frame(frame, direction)


class PipecatVADSession:
    """Long-lived Pipecat VAD pipeline for one browser microphone session."""

    def __init__(self) -> None:
        self.events: asyncio.Queue = asyncio.Queue()
        self.collector = VoiceActivityCollector(self.events)
        self.vad = VADProcessor(
            vad_analyzer=SileroVADAnalyzer(
                sample_rate=16000,
                params=VADParams(
                    confidence=0.7,
                    start_secs=0.25,
                    stop_secs=0.45,
                    min_volume=0.6,
                ),
            )
        )
        self.pipeline = Pipeline([self.vad, self.collector])
        self.task = PipelineTask(
            self.pipeline,
            params=PipelineParams(
                allow_interruptions=True,
                audio_in_sample_rate=16000,
                audio_out_sample_rate=24000,
                enable_metrics=False,
                enable_usage_metrics=False,
            ),
            enable_rtvi=False,
            enable_turn_tracking=False,
            idle_timeout_secs=None,
        )
        self.runner = PipelineRunner(handle_sigint=False, handle_sigterm=False)
        self.runner_task: asyncio.Task | None = None
        self.started = asyncio.Event()
        self.closed = False

    async def start(self) -> None:
        @self.task.event_handler("on_pipeline_started")
        async def on_pipeline_started(_task, _frame) -> None:
            self.started.set()

        self.runner_task = asyncio.create_task(self.runner.run(self.task))
        try:
            await asyncio.wait_for(self.started.wait(), timeout=15)
        except BaseException:
            await self.close()
            raise

    def set_assistant_speaking(self, speaking: bool) -> None:
        self.collector.assistant_speaking = speaking

    async def push_audio(self, pcm: bytes) -> None:
        if self.closed:
            raise RuntimeError("Pipecat VAD session is closed")
        if not pcm or len(pcm) % 2:
            raise ValueError("Audio must contain complete 16-bit PCM samples")
        await self.task.queue_frame(
            InputAudioRawFrame(audio=pcm, sample_rate=16000, num_channels=1)
        )

    async def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.runner_task and not self.runner_task.done():
            try:
                await self.task.cancel(reason="Voice WebSocket closed")
                await asyncio.wait_for(self.runner_task, timeout=5)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self.runner_task.cancel()
                await asyncio.gather(self.runner_task, return_exceptions=True)

