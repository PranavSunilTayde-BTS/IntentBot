from fastapi.testclient import TestClient
from pipecat.serializers.protobuf import ProtobufFrameSerializer

from app.config import Settings
from app.main import create_app


def build_client() -> TestClient:
    settings = Settings(
        openai_api_key="test-openai-key",
    )
    return TestClient(create_app(settings))


def test_liveness_and_readiness() -> None:
    with build_client() as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").json() == {"status": "ready"}


def test_health_endpoints_do_not_require_smallest_credentials() -> None:
    with build_client() as client:
        assert client.get("/readyz").json() == {"status": "ready"}


def test_voice_websocket_uses_audio_and_protobuf(monkeypatch) -> None:
    import app.main as main_module

    settings = Settings(openai_api_key="test-openai-key")
    calls = []

    async def fake_run_pipeline(transport, runner_args, active_settings) -> None:
        calls.append((transport, runner_args, active_settings))

    monkeypatch.setattr(main_module, "run_pipeline", fake_run_pipeline)
    with TestClient(main_module.create_app(settings)) as client:
        with client.websocket_connect("/ws/voice"):
            pass

    assert len(calls) == 1
    transport, _runner_args, active_settings = calls[0]
    assert isinstance(transport._params.serializer, ProtobufFrameSerializer)
    assert transport._params.audio_in_enabled is True
    assert transport._params.audio_out_enabled is True
    assert active_settings is settings