"""FastAPI application and Azure OpenAI chat endpoint."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger
from openai import AsyncAzureOpenAI
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.prompts import SYSTEM_PROMPT
from app.speech import synthesize_smallest_speech


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(max_length=24)


class ChatResponse(BaseModel):
    reply: str


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1200)


def create_app(settings: Settings = None) -> FastAPI:
    """Create the API app; settings can be injected for tests/deployments."""
    active_settings = settings or get_settings()
    azure_client: Optional[AsyncAzureOpenAI] = None
    if active_settings.azure_openai_endpoint and active_settings.azure_openai_api_key:
        azure_client = AsyncAzureOpenAI(
            api_key=active_settings.azure_openai_api_key,
            azure_endpoint=active_settings.azure_openai_endpoint,
            api_version=active_settings.azure_openai_api_version,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        active_settings.validate()
        logger.info("Azure OpenAI voice assistant API starting")
        yield
        if azure_client:
            await azure_client.close()
        logger.info("Azure OpenAI voice assistant API stopped")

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

    @app.post("/api/chat", response_model=ChatResponse, tags=["voice"])
    async def chat(request: ChatRequest) -> ChatResponse:
        if azure_client is None:
            raise HTTPException(status_code=503, detail="Azure OpenAI is not configured")
        if request.messages and request.messages[-1].role != "user":
            raise HTTPException(status_code=400, detail="The last conversation message must be from the user")
        try:
            result = await azure_client.chat.completions.create(
                model=active_settings.azure_openai_deployment,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *[message.model_dump() for message in request.messages],
                ],
                temperature=0.3,
                max_tokens=120,
            )
            reply = result.choices[0].message.content
            if not reply:
                raise HTTPException(status_code=502, detail="Azure OpenAI returned an empty reply")
            return ChatResponse(reply=reply)
        except HTTPException:
            raise
        except Exception as error:
            logger.exception("Azure OpenAI chat request failed")
            status_code = getattr(error, "status_code", None)
            if status_code in (401, 403):
                detail = f"Azure OpenAI rejected the credential (HTTP {status_code}); verify the Azure key and resource endpoint."
            elif status_code == 404:
                detail = "Azure OpenAI deployment was not found; check AZURE_OPENAI_DEPLOYMENT."
            else:
                detail = "Azure OpenAI chat request failed; check the backend log for the provider error."
            raise HTTPException(status_code=502, detail=detail) from None

    @app.post("/api/speech", tags=["voice"])
    async def speech(request: SpeechRequest) -> Response:
        """Synthesize assistant speech through Pipecat's Smallest TTS service."""
        try:
            audio = await synthesize_smallest_speech(request.text, active_settings)
            return Response(content=audio, media_type="audio/wav")
        except Exception as error:
            logger.exception("Smallest TTS request failed")
            response_status = getattr(getattr(error, "response", None), "status_code", None)
            response_status = response_status or getattr(error, "status_code", None)
            if response_status in (401, 403) or "403" in str(error) or "401" in str(error):
                detail = "Smallest AI rejected the TTS request. Check the Smallest API key, enabled model, and voice permissions."
            else:
                detail = "Smallest TTS could not generate audio. Check the backend log for provider details."
            raise HTTPException(status_code=502, detail=detail) from None

    frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    app.state.settings = active_settings
    return app


app = create_app()