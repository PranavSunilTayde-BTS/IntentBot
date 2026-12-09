"""FastAPI application and Azure OpenAI chat endpoint."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger
from openai import AsyncAzureOpenAI
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.prompts import SYSTEM_PROMPT
from app.speech import (
    initialize_tts,
    shutdown_tts,
    StreamingAzureTTS,
    synthesize_azure_speech,
    transcribe_azure_speech,
)
from rag.chain import answer_question, classify_customer_message
from rag.pipecat_tools import search_personal_loan_knowledge

MAX_AUDIO_BYTES = 1_000_000
MAX_SILENCE_PROMPTS = 2
MAX_OUT_OF_CONTEXT_PROMPTS = 3
SILENCE_PROMPT_TEXT = "Kya aapko meri awaaz aa rahi hai?"
FINAL_SILENCE_TEXT = "Mujhe lag raha hai ki aap is samay vyast hai. Aapka din shubh rahe."
OUT_OF_CONTEXT_TEXT = (
    "Maaf kijiye, main sirf personal loan se judi jaankari de sakti hoon. "
    "Kripya personal loan ke baare mein poochhiye."
)
FINAL_OUT_OF_CONTEXT_TEXT = (
    "Maaf kijiye, main sirf personal loan se judi jaankari mein madad kar sakti hoon. "
    "Aapka samay dene ke liye dhanyavaad. Goodbye."
)
silence_sessions: dict[str, int] = {}


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(max_length=24)
    out_of_context_count: int = Field(default=0, ge=0, le=MAX_OUT_OF_CONTEXT_PROMPTS)


class ChatResponse(BaseModel):
    reply: str
    out_of_context_count: int = 0
    end_call: bool = False


class SilenceRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=128)


class SilenceResponse(BaseModel):
    reply: str
    silence_prompt_count: int = 0
    end_call: bool = False


class SpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1200)


class TranscriptionResponse(BaseModel):
    text: str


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
        global tts_manager

        active_settings.validate()
        logger.info("Azure OpenAI voice assistant API starting")
        try:
            if not active_settings.azure_speech_endpoint:
                await initialize_tts(active_settings)
            yield
        finally:
            await shutdown_tts()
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

    @app.websocket("/ws/tts")
    async def tts_websocket(websocket: WebSocket):
        await websocket.accept()
        tts_session: StreamingAzureTTS | None = None

        try:
            tts_session = StreamingAzureTTS(active_settings)
            await tts_session.start()

            await websocket.send_json({"type": "ready"})
            speak_task: asyncio.Task | None = None

            while True:
                data = await websocket.receive_json()
                message_type = data.get("type")

                if message_type == "cancel":
                    await tts_session.cancel()
                    if speak_task and not speak_task.done():
                        speak_task.cancel()
                    continue

                if message_type == "speak":
                    if speak_task and not speak_task.done():
                        await tts_session.cancel()
                        speak_task.cancel()
                    speak_task = asyncio.create_task(
                        tts_session.speak(data.get("text", ""), websocket)
                    )

        except WebSocketDisconnect:
            logger.debug("TTS WebSocket client disconnected")
            if tts_session:
                await tts_session.mark_disconnected()

        except Exception as exc:
            logger.exception("TTS WebSocket error: {}", exc)
            try:
                await websocket.send_json(
                    {
                        "type": "error",
                        "message": (
                            "Azure Speech could not initialize TTS. Check the "
                            "Speech region and credentials."
                        ),
                    }
                )
            except Exception:
                logger.debug("Could not send TTS error to disconnected client")

        finally:
            if 'speak_task' in locals() and speak_task and not speak_task.done():
                speak_task.cancel()
                await asyncio.gather(speak_task, return_exceptions=True)
            if tts_session:
                await tts_session.close()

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
            out_of_context_count = request.out_of_context_count
            if request.messages:
                question = request.messages[-1].content
                category, search_query = await classify_customer_message(
                    azure_client,
                    active_settings.azure_openai_deployment,
                    question,
                )
                if category == "PERSONAL_LOAN_QUERY":
                    retrieved_results = await search_personal_loan_knowledge(
                        active_settings,
                        search_query or question,
                    )
                    answer = await answer_question(
                        azure_client,
                        active_settings.azure_openai_deployment,
                        question,
                        search_query or question,
                        retrieved_results=retrieved_results,
                    )
                    if answer is None:
                        category = "OTHER_QUERY"
                    else:
                        return ChatResponse(
                            reply=answer,
                            out_of_context_count=out_of_context_count,
                        )

                if category != "CONVERSATION":
                    out_of_context_count += 1
                    if out_of_context_count > MAX_OUT_OF_CONTEXT_PROMPTS:
                        return ChatResponse(
                            reply=FINAL_OUT_OF_CONTEXT_TEXT,
                            out_of_context_count=out_of_context_count,
                            end_call=True,
                        )
                    return ChatResponse(
                        reply=OUT_OF_CONTEXT_TEXT,
                        out_of_context_count=out_of_context_count,
                    )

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
            return ChatResponse(
                reply=reply,
                out_of_context_count=out_of_context_count,
            )
        except HTTPException:
            raise
        except Exception as error:
            status_code = getattr(error, "status_code", None)
            logger.exception(
                "Azure OpenAI chat request failed ({}; HTTP {})",
                type(error).__name__,
                status_code or "unknown",
            )
            if status_code in (401, 403):
                detail = f"Azure OpenAI rejected the credential (HTTP {status_code}); verify the Azure key and resource endpoint."
            elif status_code == 404:
                detail = "Azure OpenAI deployment was not found; check AZURE_OPENAI_DEPLOYMENT."
            else:
                detail = "Azure OpenAI chat request failed; check the backend log for the provider error."
            raise HTTPException(status_code=502, detail=detail) from None

    @app.post("/api/silence/check", response_model=SilenceResponse, tags=["voice"])
    async def silence_check(request: SilenceRequest) -> SilenceResponse:
        """Return the next telephony silence prompt or final closing."""
        prompt_count = silence_sessions.get(request.session_id, 0)

        if prompt_count < MAX_SILENCE_PROMPTS:
            silence_sessions[request.session_id] = prompt_count + 1
            return SilenceResponse(
                reply=SILENCE_PROMPT_TEXT,
                silence_prompt_count=prompt_count + 1,
                end_call=False,
            )

        silence_sessions.pop(request.session_id, None)
        return SilenceResponse(
            reply=FINAL_SILENCE_TEXT,
            silence_prompt_count=MAX_SILENCE_PROMPTS,
            end_call=True,
        )

    @app.post("/api/silence/reset", tags=["voice"])
    async def silence_reset(request: SilenceRequest) -> dict:
        silence_sessions.pop(request.session_id, None)
        return {"status": "reset"}

    @app.post("/api/silence/end", tags=["voice"])
    async def silence_end(request: SilenceRequest) -> dict:
        silence_sessions.pop(request.session_id, None)
        return {"status": "ended"}

    @app.post("/api/speech", tags=["voice"])
    async def speech(request: SpeechRequest) -> Response:
        """Synthesize assistant speech through the configured Azure Speech service."""
        try:
            audio = await synthesize_azure_speech(request.text, active_settings)
            media_type = "audio/mpeg" if active_settings.azure_speech_endpoint else "audio/wav"
            return Response(content=audio, media_type=media_type)
        except Exception as error:
            if "401" in str(error) or "403" in str(error):
                logger.error("Azure Speech TTS authentication failed (HTTP 401/403)")
                detail = "Azure Speech rejected the request. Check AZURE_SPEECH_KEY and AZURE_SPEECH_REGION."
            else:
                logger.error("Azure Speech TTS request failed ({})", type(error).__name__)
                detail = "Azure Speech could not generate audio. Check the backend log and verify the speech resource region and voice."
            raise HTTPException(status_code=502, detail=detail) from None

    @app.post("/api/transcribe", response_model=TranscriptionResponse, tags=["voice"])
    async def transcribe(request: Request) -> TranscriptionResponse:
        """Transcribe mono 16 kHz signed 16-bit PCM through Azure Speech."""
        if request.headers.get("content-type", "").split(";", 1)[0].strip() != "application/octet-stream":
            raise HTTPException(status_code=415, detail="Audio must use application/octet-stream content type")

        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_AUDIO_BYTES:
                    raise HTTPException(status_code=413, detail="Audio exceeds the 1 MB limit")
            except ValueError as error:
                raise HTTPException(status_code=400, detail="Invalid Content-Length header") from error

        audio = bytearray()
        async for chunk in request.stream():
            audio.extend(chunk)
            if len(audio) > MAX_AUDIO_BYTES:
                raise HTTPException(status_code=413, detail="Audio exceeds the 1 MB limit")
        if not audio:
            raise HTTPException(status_code=400, detail="Audio body is empty")
        if len(audio) % 2:
            raise HTTPException(status_code=400, detail="Audio must contain complete 16-bit PCM samples")

        try:
            text = await transcribe_azure_speech(bytes(audio), active_settings)
            return TranscriptionResponse(text=text)
        except Exception as error:
            if "401" in str(error) or "403" in str(error):
                logger.error("Azure Speech STT authentication failed (HTTP 401/403)")
                detail = "Azure Speech rejected the request. Check AZURE_SPEECH_KEY and AZURE_SPEECH_REGION."
            else:
                logger.error("Azure Speech STT request failed ({})", type(error).__name__)
                detail = "Azure Speech could not transcribe audio. Check the backend log and verify the speech resource region."
            raise HTTPException(status_code=502, detail=detail) from None

    frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if frontend_dist.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    app.state.settings = active_settings
    return app


app = create_app()