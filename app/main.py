"""FastAPI application and WebSocket voice endpoint."""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.runner.types import RunnerArguments
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from app.bot import run_pipeline
from app.config import Settings, get_settings


def create_app(settings: Settings = None) -> FastAPI:
    """Create the API app; settings can be injected for tests/deployments."""
    active_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        active_settings.validate()
        logger.info("Voice assistant API starting")
        yield
        logger.info("Voice assistant API stopped")

    app = FastAPI(
        title="Bajaj Markets Voice Assistant",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(active_settings.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.get("/healthz", tags=["operations"])
    async def liveness() -> dict:
        return {"status": "ok"}

    @app.get("/readyz", tags=["operations"])
    async def readiness() -> dict:
        try:
            active_settings.validate()
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail="Required services are not configured") from error
        return {"status": "ready"}

    @app.websocket("/ws/voice")
    async def voice_session(websocket: WebSocket) -> None:
        await websocket.accept()
        logger.info("Voice WebSocket connected")
        transport = FastAPIWebsocketTransport(
            websocket,
            params=FastAPIWebsocketParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
                serializer=ProtobufFrameSerializer(),
            ),
        )
        try:
            await run_pipeline(transport, RunnerArguments(), active_settings)
        except Exception:
            logger.exception("Voice WebSocket session failed")
            try:
                await websocket.close(code=1011, reason="Voice session failed")
            except Exception:
                pass

    frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    app.state.settings = active_settings
    return app


app = create_app()