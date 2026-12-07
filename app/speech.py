"""Azure Speech text-to-speech through Pipecat's official service."""

import asyncio
import io
import wave

import azure.cognitiveservices.speech as speechsdk
from pipecat.frames.frames import (
    EndFrame,
    ErrorFrame,
    Frame,
    InputAudioRawFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.azure.stt import AzureSTTService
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

class TranscriptionCollector(FrameProcessor):
    """Collect a final transcription from the Pipecat STT pipeline."""

    def __init__(self) -> None:
        super().__init__(name="AzureSpeechTranscriptionCollector")
        self.transcription: str | None = None
        self.errors: list[str] = []
        self.completed = asyncio.Event()


    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and direction == FrameDirection.DOWNSTREAM:
            self.transcription = frame.text
            self.completed.set()
        elif isinstance(frame, ErrorFrame):
            self.errors.append(frame.error)
            self.completed.set()
        await self.push_frame(frame, direction)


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


async def transcribe_azure_speech(audio: bytes, settings: Settings) -> str:
    """Transcribe one mono, 16 kHz, signed 16-bit PCM utterance with Azure Speech."""
    if not audio or len(audio) % 2:
        raise ValueError("Audio must contain non-empty, 16-bit PCM samples")

    stt = _create_azure_stt(settings)
    collector = TranscriptionCollector()
    pipeline = Pipeline([stt, collector])
    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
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

    @task.event_handler("on_pipeline_error")
    async def on_pipeline_error(_task, frame) -> None:
        collector.errors.append(str(getattr(frame, "error", frame)))
        collector.completed.set()

    runner_task = asyncio.create_task(runner.run(task))
    try:
        await asyncio.wait_for(started.wait(), timeout=10)
        await task.queue_frame(
            InputAudioRawFrame(audio=audio, sample_rate=16000, num_channels=1)
        )
        try:
            await asyncio.wait_for(collector.completed.wait(), timeout=12)
        except asyncio.TimeoutError:
            return ""
    finally:
        if not runner_task.done():
            await task.cancel(reason="Azure Speech STT request completed")
            try:
                await asyncio.wait_for(runner_task, timeout=5)
            except asyncio.TimeoutError:
                runner_task.cancel()
                await asyncio.gather(runner_task, return_exceptions=True)

    if collector.errors:
        raise RuntimeError(collector.errors[0])
    return collector.transcription or ""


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