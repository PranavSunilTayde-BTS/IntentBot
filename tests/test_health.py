import asyncio
import wave
from io import BytesIO
from types import SimpleNamespace

from fastapi.testclient import TestClient
from pipecat.frames.frames import TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection

from app.config import Settings
from app.main import create_app
from app.prompts import SYSTEM_PROMPT


def build_client() -> TestClient:
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-mini",
    )
    return TestClient(create_app(settings))


def test_liveness_and_readiness() -> None:
    with build_client() as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").json() == {"status": "ready"}


def test_azure_chat_uses_configured_deployment(monkeypatch) -> None:
    import app.main as main_module

    calls: list[dict] = []

    class FakeAzureClient:
        def __init__(self, **_kwargs) -> None:
            self.chat = SimpleNamespace(completions=self)

        async def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Namaste!"))]
            )

        async def close(self) -> None:
            return None

    monkeypatch.setattr(main_module, "AsyncAzureOpenAI", FakeAzureClient)
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-mini",
    )
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/chat", json={"messages": []})

    assert response.status_code == 200
    assert response.json() == {"reply": "Namaste!"}
    assert calls[0]["model"] == "gpt-4o-mini"
    assert calls[0]["messages"][0]["role"] == "system"


def test_assistant_prompt_allows_only_one_respectful_follow_up_after_mild_no() -> None:
    prompt = " ".join(SYSTEM_PROMPT.split())

    assert "make exactly one gentle follow-up offer" in prompt
    assert "If the customer says no again, clearly declines, asks not to be contacted" in prompt
    assert "accept immediately, thank them, and do not pitch again" in prompt


def test_azure_chat_key_can_be_reused_from_openai_api_key_env(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "one-azure-key")
    monkeypatch.setenv("AZURE_SPEECH_KEY", "speech-test-key")
    monkeypatch.setenv("AZURE_SPEECH_REGION", "eastus")
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com/")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
    monkeypatch.setenv("AZURE_OPENAI_API_VERSION", "2024-09-01-preview")

    settings = Settings.from_environment()
    settings.validate()

    assert settings.azure_openai_api_key == "one-azure-key"
    assert settings.azure_openai_endpoint == "https://example.openai.azure.com/"
    assert settings.azure_openai_deployment == "gpt-4o-mini"
    assert settings.azure_openai_api_version == "2024-09-01-preview"


def test_required_azure_speech_region_is_validated() -> None:
    settings = Settings(
        openai_api_key="azure-key",
        azure_speech_key="speech-key",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-mini",
    )

    try:
        settings.validate()
    except RuntimeError as error:
        assert "AZURE_SPEECH_REGION" in str(error)
    else:
        raise AssertionError("Missing Azure Speech region should fail validation")


def test_unsupported_azure_speech_region_is_rejected() -> None:
    settings = Settings(
        openai_api_key="azure-key",
        azure_speech_key="speech-key",
        azure_speech_region="southindia",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-mini",
    )

    try:
        settings.validate()
    except RuntimeError as error:
        assert "does not support standalone Speech processing" in str(error)
        assert "matching credentials" in str(error)
    else:
        raise AssertionError("Unsupported standalone Speech region should fail validation")


def test_azure_speech_uses_pipecat_tts_and_region(monkeypatch) -> None:
    import app.speech as speech_module

    pcm_chunk = b"\x00\x00" * 240
    calls = {}

    class FakeAzureTTS:
        class Settings:
            def __init__(self, **kwargs) -> None:
                self.__dict__.update(kwargs)

        def __init__(self, **kwargs) -> None:
            calls["tts"] = kwargs

    class FakePipeline:
        def __init__(self, processors) -> None:
            self.processors = processors

    class FakeTask:
        def __init__(self, pipeline, **_kwargs) -> None:
            self.pipeline = pipeline
            self.handlers = {}
            self.frames_queued = asyncio.Event()

        def event_handler(self, event_name):
            def register(handler):
                self.handlers[event_name] = handler
                return handler
            return register

        async def queue_frames(self, frames) -> None:
            calls["frames"] = frames
            self.frames_queued.set()

    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            pass

        async def run(self, task) -> None:
            await task.handlers["on_pipeline_started"](task, None)
            await task.frames_queued.wait()
            task.pipeline.processors[-1].audio.extend(pcm_chunk)

    monkeypatch.setattr(speech_module, "AzureTTSService", FakeAzureTTS)
    monkeypatch.setattr(speech_module, "Pipeline", FakePipeline)
    monkeypatch.setattr(speech_module, "PipelineTask", FakeTask)
    monkeypatch.setattr(speech_module, "PipelineRunner", FakeRunner)
    settings = Settings(
        openai_api_key="azure-key",
        azure_speech_key="speech-platform-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-mini",
    )

    with TestClient(create_app(settings)) as client:
        response = client.post("/api/speech", json={"text": "Namaste"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/wav")
    assert calls["tts"]["api_key"] == "speech-platform-key"
    assert calls["tts"]["region"] == "eastus"
    assert calls["tts"]["settings"].voice == "hi-IN-SwaraNeural"
    with wave.open(BytesIO(response.content), "rb") as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnchannels() == 1


def test_azure_speech_transcription_uses_server_stt(monkeypatch) -> None:
    import app.main as main_module

    calls = {}

    async def fake_transcribe(audio, settings):
        calls["audio"] = audio
        calls["settings"] = settings
        return "Namaste"

    monkeypatch.setattr(main_module, "transcribe_azure_speech", fake_transcribe)
    with TestClient(create_app(Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-mini",
    ))) as client:
        response = client.post(
            "/api/transcribe",
            content=b"\x00\x00" * 1600,
            headers={"Content-Type": "application/octet-stream"},
        )

    assert response.status_code == 200
    assert response.json() == {"text": "Namaste"}
    assert calls["audio"] == b"\x00\x00" * 1600
    assert calls["settings"].azure_speech_region == "eastus"


def test_azure_speech_transcription_rejects_invalid_audio_payloads() -> None:
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-mini",
    )
    with TestClient(create_app(settings)) as client:
        wrong_type = client.post(
            "/api/transcribe",
            content=b"\x00\x00",
            headers={"Content-Type": "audio/webm"},
        )
        odd_length = client.post(
            "/api/transcribe",
            content=b"\x00",
            headers={"Content-Type": "application/octet-stream"},
        )
        empty = client.post(
            "/api/transcribe",
            content=b"",
            headers={"Content-Type": "application/octet-stream"},
        )

    assert wrong_type.status_code == 415
    assert odd_length.status_code == 400
    assert empty.status_code == 400


def test_azure_speech_transcription_uses_pipecat_stt_and_region(monkeypatch) -> None:
    import app.speech as speech_module

    calls = {}

    class FakeAzureSTT:
        class Settings:
            def __init__(self, **kwargs) -> None:
                self.__dict__.update(kwargs)

        def __init__(self, **kwargs) -> None:
            calls["stt"] = kwargs

    class FakePipeline:
        def __init__(self, processors) -> None:
            self.processors = processors

    class FakeTask:
        def __init__(self, pipeline, **_kwargs) -> None:
            self.pipeline = pipeline
            self.handlers = {}
            self.cancelled = asyncio.Event()

        def event_handler(self, event_name):
            def register(handler):
                self.handlers[event_name] = handler
                return handler
            return register

        async def queue_frame(self, frame) -> None:
            calls["frame"] = frame
            collector = self.pipeline.processors[-1]
            await collector.process_frame(
                TranscriptionFrame(
                    text="Namaste",
                    user_id="test-user",
                    timestamp="2026-01-01T00:00:00Z",
                ),
                FrameDirection.DOWNSTREAM,
            )

        async def cancel(self, **_kwargs) -> None:
            self.cancelled.set()

    class FakeRunner:
        def __init__(self, **_kwargs) -> None:
            pass

        async def run(self, task) -> None:
            await task.handlers["on_pipeline_started"](task, None)
            await task.cancelled.wait()

    monkeypatch.setattr(speech_module, "AzureSTTService", FakeAzureSTT)
    monkeypatch.setattr(speech_module, "Pipeline", FakePipeline)
    monkeypatch.setattr(speech_module, "PipelineTask", FakeTask)
    monkeypatch.setattr(speech_module, "PipelineRunner", FakeRunner)
    settings = Settings(
        openai_api_key="test-azure-key",
        azure_speech_key="speech-test-key",
        azure_speech_region="eastus",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-mini",
    )

    transcript = asyncio.run(
        speech_module.transcribe_azure_speech(b"\x00\x00" * 1600, settings)
    )

    assert transcript == "Namaste"
    assert calls["stt"]["api_key"] == "speech-test-key"
    assert calls["stt"]["region"] == "eastus"
    assert calls["stt"]["sample_rate"] == 16000
    assert calls["stt"]["settings"].language.value == "hi-IN"
    assert calls["frame"].audio == b"\x00\x00" * 1600
    assert calls["frame"].sample_rate == 16000
    assert calls["frame"].num_channels == 1
