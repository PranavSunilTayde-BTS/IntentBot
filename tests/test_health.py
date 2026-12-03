from fastapi.testclient import TestClient
from types import SimpleNamespace

from app.config import Settings
from app.main import create_app


def build_client() -> TestClient:
    settings = Settings(
        openai_api_key="test-openai-key",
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
        azure_openai_endpoint="https://example.openai.azure.com/",
    )

    try:
        settings.validate()
    except RuntimeError as error:
        assert "AZURE_OPENAI_DEPLOYMENT" in str(error)
    else:
        raise AssertionError("Incomplete Azure configuration should fail validation")