"""FastAPI application and WebRTC signaling endpoints."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Set

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pipecat.runner.types import SmallWebRTCRunnerArguments
from pipecat.transports.smallwebrtc.connection import RTCIceServer
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

from app.bot import run_bot
from app.config import Settings, get_settings


def create_app(settings: Settings = None) -> FastAPI:
    """Create the API app; settings can be injected for tests/deployments."""
    active_settings = settings or get_settings()
    ice_servers = [RTCIceServer(urls=url) for url in active_settings.stun_servers]
    webrtc_handler = SmallWebRTCRequestHandler(ice_servers=ice_servers)
    session_tasks: Set[asyncio.Task] = set()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        active_settings.validate()
        logger.info("Voice assistant API starting")
        yield
        await webrtc_handler.close()
        for task in tuple(session_tasks):
            task.cancel()
        if session_tasks:
            await asyncio.gather(*session_tasks, return_exceptions=True)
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

    @app.get("/api/ice-config", tags=["voice"])
    async def ice_config() -> dict:
        # Only public STUN URLs are exposed. Do not put long-lived TURN credentials here.
        return {"iceServers": [{"urls": url} for url in active_settings.stun_servers]}

    def schedule_session(connection) -> None:
        logger.info("Starting Pipecat session for peer {}", connection.pc_id)
        runner_args = SmallWebRTCRunnerArguments(webrtc_connection=connection)
        task = asyncio.create_task(run_bot(runner_args, active_settings))
        session_tasks.add(task)

        def finish_session(completed_task: asyncio.Task) -> None:
            session_tasks.discard(completed_task)
            if completed_task.cancelled():
                return
            error = completed_task.exception()
            if error is not None:
                logger.opt(exception=error).error("Voice session pipeline failed")

        task.add_done_callback(finish_session)

    @app.post("/api/offer", tags=["voice"])
    async def create_offer(request: SmallWebRTCRequest) -> dict:
        logger.info("Received WebRTC offer")

        async def on_connection(connection) -> None:
            logger.info("WebRTC peer {} initialized", connection.pc_id)
            schedule_session(connection)

        try:
            answer = await webrtc_handler.handle_web_request(
                request=request,
                webrtc_connection_callback=on_connection,
            )
        except Exception:
            logger.exception("Failed to process WebRTC offer")
            raise
        if answer is None:
            raise HTTPException(status_code=503, detail="Could not establish WebRTC session")
        logger.info("Returned WebRTC answer for peer {}", answer.get("pc_id"))
        return answer

    @app.patch("/api/offer", tags=["voice"])
    async def patch_offer(request: SmallWebRTCPatchRequest) -> dict:
        await webrtc_handler.handle_patch_request(request)
        return {"status": "success"}

    frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    app.state.settings = active_settings
    app.state.webrtc_handler = webrtc_handler
    app.state.session_tasks = session_tasks
    return app


app = create_app()