from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def build_client() -> TestClient:
    settings = Settings(
        smallest_api_key="test-smallest-key",
        openai_api_key="test-openai-key",
    )
    return TestClient(create_app(settings))


def test_liveness_and_readiness() -> None:
    with build_client() as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").json() == {"status": "ready"}


def test_ice_configuration_contains_only_public_urls() -> None:
    with build_client() as client:
        response = client.get("/api/ice-config")
        assert response.status_code == 200
        assert response.json() == {
            "iceServers": [{"urls": "stun:stun.l.google.com:19302"}]
        }