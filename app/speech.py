"""Azure Speech text-to-speech through Pipecat's official service."""

import asyncio
import io
import wave

import logging

import time

import numpy as np

import azure.cognitiveservices.speech as speechsdk
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStoppedFrame
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.azure.stt import AzureSTTService
from pipecat.services.azure.tts import AzureTTSService
from pipecat.transcriptions.language import Language

from app.config import Settings

logger=logging.getLogger(__name__)

class AudioCollector(FrameProcessor):
    """Collect generated PCM audio and detect TTS completion."""

    def __init__(self) -> None:
        super().__init__(name="AzureSpeechAudioCollector")
        self.audio = bytearray()
        self.errors: list[str] = []
        self.finished = asyncio.Event()

    def reset(self) -> None:
        self.audio.clear()
        self.errors.clear()
        self.finished.clear()

    async def process_frame(
        self,
        frame: Frame,
        direction: FrameDirection
    ) -> None:
        await super().process_frame(frame, direction)

        if direction == FrameDirection.DOWNSTREAM:
            if isinstance(frame, TTSAudioRawFrame):
                self.audio.extend(frame.audio)

            elif isinstance(frame, ErrorFrame):
                self.errors.append(frame.error)
                self.finished.set()

            elif isinstance(frame, TTSStoppedFrame):
                self.finished.set()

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
            push_stop_frames=True,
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


class TranscriptionCollector(FrameProcessor):

    def __init__(self):
        super().__init__(
            name="AzureSpeechTranscriptionCollector"
        )

        self.text_parts = []
        self.errors = []
        self.completed = asyncio.Event()
        self.completion_task = None

    def reset(self):
        self.text_parts.clear()
        self.errors.clear()
        self.completed.clear()

        if self.completion_task and not self.completion_task.done():
            self.completion_task.cancel()

        self.completion_task = None

    async def _complete_after_quiet_period(self):
        try:
            await asyncio.sleep(0.7)
            self.completed.set()
        except asyncio.CancelledError:
            pass

    async def process_frame(self, frame, direction):

        await super().process_frame(frame, direction)

        if direction == FrameDirection.DOWNSTREAM:

            if isinstance(frame, TranscriptionFrame):

                text = frame.text.strip()

                if text:
                    self.text_parts.append(text)

                    if (
                        self.completion_task
                        and not self.completion_task.done()
                    ):
                        self.completion_task.cancel()

                    self.completion_task = asyncio.create_task(
                        self._complete_after_quiet_period()
                    )

            elif isinstance(frame, ErrorFrame):

                self.errors.append(frame.error)
                self.completed.set()

        await self.push_frame(frame, direction)

class PersistentAzureSTT:

    def __init__(self, settings: Settings):
        self.settings = settings

        self.stt = None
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
        """Initialize the STT pipeline once."""

        self.stt = _create_azure_stt(self.settings)

        self.collector = TranscriptionCollector()

        self.pipeline = Pipeline([
            self.stt,
            self.collector,
        ])

        self.task = PipelineTask(
            self.pipeline,
            params=PipelineParams(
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

            print("[STT] Persistent pipeline started")

        except Exception:
            await self.close()
            raise

    async def transcribe(self, audio: bytes) -> str:
        """Transcribe audio using the existing pipeline."""

        if self.closed or self.failed:
            raise RuntimeError("Persistent STT pipeline is unavailable")

        async with self.lock:

            self.collector.reset()

            try:
                await self.task.queue_frames([
                    InputAudioRawFrame(
                        audio,
                        sample_rate=16000,
                        num_channels=1,
                    )
                ])

                await asyncio.wait_for(
                    self.collector.completed.wait(),
                    timeout=12,
                )

                if self.collector.errors:
                    raise RuntimeError(
                        self.collector.errors[0]
                    )

                if not self.collector.text_parts:
                    return ""

                return " ".join(self.collector.text_parts)

            except Exception:
                self.failed = True
                raise

    async def close(self):
        """Close the persistent STT pipeline."""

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

        print("[STT] Persistent pipeline stopped")


def _create_azure_stt(settings: Settings) -> AzureSTTService:
    stt_options: dict[str, object] = {
        "api_key": settings.azure_speech_key,
        "sample_rate": 16000,
        "settings": AzureSTTService.Settings(language=Language.HI_IN),
    }
    if settings.azure_speech_endpoint:
        stt_options["private_endpoint"] = settings.azure_speech_endpoint
    else:
        stt_options["region"] = settings.azure_speech_region
    return AzureSTTService(**stt_options)


async def transcribe_azure_speech(
    audio: bytes,
    settings: Settings,
) -> str:

    audio = trim_silence(audio)

    if not audio or len(audio) % 2:
        raise ValueError(
            "Audio must contain non-empty, 16-bit PCM samples"
        )

    if stt_manager is None:
        raise RuntimeError("STT manager is not initialized")

    return await stt_manager.transcribe(audio)


async def synthesize_azure_speech(
    text: str,
    settings: Settings
) -> bytes:

    if settings.azure_speech_endpoint:
        return await asyncio.to_thread(
            _synthesize_with_endpoint,
            text,
            settings,
        )

    if tts_manager is None:
        raise RuntimeError("TTS manager is not initialized")

    return await tts_manager.synthesize(text)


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
        await task.queue_frames([TTSSpeakFrame(text)])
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
    padding_ms: int = 200,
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
    end = min(len(samples), active[-1] + padding_samples)

    trimmed = samples[start:end]

    return trimmed.tobytes()

stt_manager: PersistentAzureSTT | None = None


async def initialize_stt(settings: Settings):
    global stt_manager

    stt_manager = PersistentAzureSTT(settings)
    await stt_manager.start()


async def shutdown_stt():
    global stt_manager

    if stt_manager:
        await stt_manager.close()
        stt_manager = None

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

        self.collector = WebSocketAudioCollector()

        self.tts = self._create_tts()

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

        self.runner_task = None
        self.started = asyncio.Event()
        self.lock = asyncio.Lock()

    def _create_tts(self):

        options = {
            "api_key": self.settings.azure_speech_key,
            "settings": AzureTTSService.Settings(
                voice=self.settings.azure_speech_voice,
                language=Language.HI_IN,
                rate="1.3",
            ),
            "sample_rate": 24000,
            "push_start_frame": True,
            "push_stop_frames": True,
        }

        if self.settings.azure_speech_endpoint:
            options["private_endpoint"] = (
                self.settings.azure_speech_endpoint
            )
        else:
            options["region"] = self.settings.azure_speech_region

        return AzureTTSService(**options)

    async def start(self):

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

    async def speak(self, text, websocket):

        if not text or not text.strip():
            return

        async with self.lock:

            # Create a fresh queue for this response.
            self.collector.audio_queue = asyncio.Queue()
            audio_queue = self.collector.audio_queue

            await self.task.queue_frame(
                TTSSpeakFrame(text.strip())
            )

            try:
                while True:

                    item = await asyncio.wait_for(
                        audio_queue.get(),
                        timeout=30,
                    )

                    # TTS response completed.
                    if item is None:
                        break

                    # Propagate TTS errors.
                    if isinstance(item, Exception):
                        raise item

                    # Send raw PCM audio immediately.
                    await websocket.send_bytes(item)

                await websocket.send_json({
                    "type": "done"
                })

            except Exception as exc:

                await websocket.send_json({
                    "type": "error",
                    "message": str(exc),
                })

                raise

    async def close(self):

        if self.runner_task and not self.runner_task.done():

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