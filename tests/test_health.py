from fastapi.testclient import TestClient
from types import SimpleNamespace
import asyncio
import wave
from io import BytesIO

from app.config import Settings
from app.main import create_app


def build_client() -> TestClient:
    settings = Settings(
        openai_api_key="test-openai-key",
        smallest_api_key="test-smallest-key",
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
        smallest_api_key="test-smallest-key",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-mini",
    )
    with TestClient(create_app(settings)) as client:
        response = client.post("/api/chat", json={"messages": []})

    assert response.status_code == 200
    assert response.json() == {"reply": "Namaste!"}
    assert calls[0]["model"] == "gpt-4o-mini"
    assert calls[0]["messages"][0]["role"] == "system"


def test_azure_key_can_be_reused_from_openai_api_key_env(monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "one-azure-key")
    monkeypatch.setenv("SMALLEST_API_KEY", "one-smallest-key")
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


def test_azure_configuration_requires_endpoint_key_and_deployment() -> None:
    settings = Settings(
        openai_api_key="speech-test-key",
        smallest_api_key="test-smallest-key",
        azure_openai_endpoint="https://example.openai.azure.com/",
    )

    try:
        settings.validate()
    except RuntimeError as error:
        assert "AZURE_OPENAI_DEPLOYMENT" in str(error)
    else:
        raise AssertionError("Incomplete Azure configuration should fail validation")


def test_smallest_speech_uses_pipecat_and_its_own_key(monkeypatch) -> None:
    import app.speech as speech_module

    calls = {}
    pcm_chunk = b"\x00\x00" * 240

    class FakeSmallestTTS:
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

    monkeypatch.setattr(speech_module, "SmallestTTSService", FakeSmallestTTS)
    monkeypatch.setattr(speech_module, "Pipeline", FakePipeline)
    monkeypatch.setattr(speech_module, "PipelineTask", FakeTask)
    monkeypatch.setattr(speech_module, "PipelineRunner", FakeRunner)
    settings = Settings(
        openai_api_key="azure-key",
        smallest_api_key="smallest-platform-key",
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_deployment="gpt-4o-mini",
    )

    with TestClient(create_app(settings)) as client:
        response = client.post("/api/speech", json={"text": "Namaste"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/wav")
    assert calls["tts"]["api_key"] == "smallest-platform-key"
    assert calls["tts"]["settings"].model == "lightning-v3.1"
    assert calls["tts"]["settings"].voice == "meher"
    with wave.open(BytesIO(response.content), "rb") as wav_file:
        assert wav_file.getframerate() == 24000
        assert wav_file.getnchannels() == 1