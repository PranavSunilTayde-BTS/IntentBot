# Bajaj Markets Voice Assistant — System Architecture

**Document status:** Source-code-verified architecture  
**Application version:** 1.0.0  
**Primary sources:** Repository source code, configuration, tests, README, Docker files

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [High-Level System Architecture](#2-high-level-system-architecture)
3. [Detailed Component Architecture](#3-detailed-component-architecture)
4. [End-to-End System Data Flow](#4-end-to-end-system-data-flow)
5. [API and Communication Architecture](#5-api-and-communication-architecture)
6. [AI and Voice Processing Architecture](#6-ai-and-voice-processing-architecture)
7. [State and Conversation Management](#7-state-and-conversation-management)
8. [Error Handling and Observability](#8-error-handling-and-observability)
9. [Security Architecture](#9-security-architecture)
10. [Deployment Architecture](#10-deployment-architecture)
11. [Technology Stack](#11-technology-stack)
12. [Project Directory Structure](#12-project-directory-structure)
13. [Limitations and Future Improvements](#13-limitations-and-future-improvements)
14. [Verification and Unverified Details](#14-verification-and-unverified-details)

---

## 1. Project Overview

Bajaj Markets Voice Assistant is a browser-based outbound-style personal-loan conversation assistant. It captures microphone audio, performs server-side or browser-side voice segmentation, transcribes speech with Azure Speech, routes customer messages through Azure OpenAI, retrieves factual personal-loan content from a local FAISS index, and returns spoken audio using Azure Speech or Pipecat/Azure TTS.

### Primary technical objectives

- Provide a React voice interface for Hindi, English, and Hinglish conversations.
- Segment microphone audio using Pipecat Silero VAD, with a browser fallback.
- Transcribe 16 kHz mono 16-bit PCM with Azure Speech.
- Classify customer messages and ground general personal-loan answers in local knowledge.
- Generate and stream 24 kHz mono 16-bit TTS PCM to the browser.
- Support interruption/cancellation while assistant audio is playing.
- Provide liveness/readiness checks and a deployable Docker container.

### Major components

- **React frontend:** microphone capture, resampling, fallback VAD, WebSockets, REST calls, state, and audio playback.
- **FastAPI backend:** routes, configuration, lifecycle, WebSockets, static frontend serving.
- **Azure integration:** Azure OpenAI chat, Azure Speech STT, Azure Speech TTS.
- **Pipecat pipeline:** Silero VAD, streaming Azure TTS, frame/turn processing, interruption broadcast.
- **RAG subsystem:** deterministic hash embeddings, FAISS retrieval, grounded Azure OpenAI answer generation.
- **Docker deployment:** two-stage frontend/backend image and Compose service.

The project does **not** implement WebRTC, RTVI, a database, CRM integration, telephony, authentication, or audio/transcript persistence.

---

## 2. High-Level System Architecture

```mermaid
flowchart LR
    U[User / Microphone]

    subgraph Browser[React Frontend]
        UI[App.tsx UI and Session State]
        CAP[Mic Capture\n16 kHz PCM resampling]
        FVAD[Browser fallback VAD\n15-second fallback activation]
        PLAY[AudioContext Playback\n24 kHz PCM]
    end

    subgraph Server[FastAPI Backend]
        API[REST API\n/app/main.py]
        VW[Voice WebSocket\n/ws/voice]
        TW[TTS WebSocket\n/ws/tts]
        CFG[Settings\n/app/config.py]
        RAG[RAG Chain\n/rag/chain.py]
        STT[Azure STT Adapter\n/app/speech.py]
        PVAD[Pipecat Silero VAD\nPipecatVADSession]
        PTTS[Pipecat / SDK TTS\nStreamingAzureTTS]
    end

    subgraph Data[Local Data]
        KB[Personal-loan Markdown]
        IDX[(FAISS loan.index)]
        META[metadata.json]
    end

    subgraph Azure[Azure Services]
        AOAI[Azure OpenAI\nChat deployment]
        AS[Azure Speech\nSTT and TTS]
    end

    U -->|microphone| CAP
    CAP -->|16 kHz PCM binary frames| VW
    CAP -->|fallback 16 kHz PCM| API
    UI -->|POST JSON| API
    UI -->|cancel / assistant_speaking| VW
    UI -->|speak / cancel JSON| TW
    TW -->|4-byte generation + 24 kHz PCM| UI
    TW <--> PTTS
    VW <--> PVAD
    PVAD -->|utterance PCM| STT
    STT --> AS
    AS -->|recognized text| STT
    API --> RAG
    RAG --> AOAI
    RAG --> IDX
    RAG --> META
    KB -. ingestion source .-> IDX
    PTTS --> AS
    AS -->|24 kHz PCM or audio| PTTS
    PLAY --> U
```

### Architecture explanation

The browser uses **WebSockets for live PCM and TTS streaming** and **REST for chat, fallback transcription, and fallback TTS**. The voice WebSocket performs server-side VAD and forwards completed utterances to Azure STT. Azure STT text is then sent back over the voice WebSocket and processed by the frontend as a user turn.

The frontend also performs `POST /api/chat`; this route classifies the latest message, optionally retrieves local loan facts, and calls Azure OpenAI. The answer is sent to the TTS WebSocket. TTS audio is returned as binary frames containing a response-generation header, allowing stale audio to be discarded after interruption.

There are separate voice and TTS WebSocket lifecycles. There is no shared server-side conversation session. Conversation history is held in React and submitted in full on each chat request.

---

## 3. Detailed Component Architecture

### 3.1 React frontend — `frontend/src/App.tsx`

- **Responsibility:** session UI, microphone lifecycle, PCM capture/resampling, server/fallback VAD, transcript state, REST calls, WebSocket communication, playback, and interruption state.
- **Input:** browser microphone, REST/WS responses, user controls.
- **Processing:**
  - Requests secure microphone access.
  - Uses `AudioContext`, `MediaStreamSource`, and deprecated `ScriptProcessorNode`.
  - Resamples captured audio to 16 kHz and converts it to little-endian 16-bit PCM.
  - Uses `/ws/voice` when available and an adaptive browser fallback otherwise.
  - Schedules 24 kHz PCM audio through `AudioBufferSourceNode` instances.
- **Output:** transcript UI, WebSocket PCM/commands, chat REST requests, spoken browser audio.
- **Dependencies:** React, Lucide, Web Audio API, Fetch, native WebSocket API.
- **Source:** `frontend/src/App.tsx`, `frontend/src/main.tsx`, `frontend/src/styles.css`.

### 3.2 Vite frontend server — `frontend/vite.config.ts`

- **Responsibility:** development build and proxying.
- **Routes proxied:** `/api`, `/ws`, `/healthz`, `/readyz`.
- **Backend target:** `http://127.0.0.1:8000`; WebSocket target `ws://127.0.0.1:8000`.
- **Source:** `frontend/vite.config.ts`.

### 3.3 FastAPI application — `app/main.py`

- **Responsibility:** application construction, lifespan, REST routes, voice/TTS WebSockets, CORS, static frontend mounting.
- **Input:** HTTP requests, WebSocket text/binary frames.
- **Processing:** request validation, Azure client calls, Pipecat session management, synthesis session management.
- **Output:** JSON responses, binary/JSON WebSocket events, static frontend files.
- **Communication:** Azure OpenAI SDK, Azure Speech, Pipecat, local RAG modules.
- **Source:** `app/main.py`.

### 3.4 Settings — `app/config.py`

- **Responsibility:** load `.env` and environment variables, normalize Azure Speech endpoint, validate required service configuration.
- **Input:** environment variables.
- **Processing:** Pydantic-free frozen dataclass settings and startup validation.
- **Output:** `Settings` injected into app and speech modules.
- **Source:** `app/config.py`, `.env.example`.

### 3.5 Azure STT/TTS adapter — `app/speech.py`

- **Responsibility:** Azure Speech one-shot recognition, trimming silence, speech synthesis, endpoint PCM synthesis, and Pipecat pipeline integration.
- **STT input:** raw mono 16 kHz 16-bit PCM.
- **STT output:** recognized text or provider error.
- **TTS input:** text plus `Settings`.
- **TTS output:** MP3, WAV, or streamed 24 kHz PCM.
- **Source:** `app/speech.py`.

### 3.6 Pipecat VAD session — `app/speech.py`

- **Responsibility:** Silero VAD pipeline, utterance segmentation, 250 ms pre-roll, 20-second utterance cap, idle monitoring, and interruption events.
- **Input:** `InputAudioRawFrame` frames containing 16 kHz PCM.
- **Processing:** VAD processor emits start/stop frames; collector assembles utterance and emits events.
- **Output:** `speech_started`, `interruption`, `utterance`, `idle` events.
- **Source:** `app/speech.py:720-895`.

### 3.7 Pipecat streaming TTS — `app/speech.py`

- **Responsibility:** stream Azure TTS frames over `/ws/tts`, generation invalidation, pending-audio discard, public interruption broadcast.
- **Input:** text and response-generation ID.
- **Processing:** TTSSpeakFrame enters the Azure TTS pipeline; collector forwards PCM frames to an asyncio queue.
- **Output:** 4-byte generation + raw 24 kHz PCM frames, `done`, `stop`, or `error` JSON.
- **Source:** `app/speech.py:419-702`.

### 3.8 Chat and RAG orchestrator — `rag/chain.py`

- **Responsibility:** classify a user message, retrieve loan context for general personal-loan questions, and generate a grounded answer.
- **Input:** `AsyncAzureOpenAI`, deployment name, latest customer message.
- **Processing:** Azure classification, FAISS retrieval, Azure grounded completion.
- **Output:** classification/search query or answer/`None` for unsupported content.
- **Source:** `rag/chain.py`.

### 3.9 FAISS retrieval — `rag/retriever.py`

- **Responsibility:** load the local FAISS index and metadata and return top cosine-similarity chunks.
- **Input:** English or normalized search query and top-k value.
- **Processing:** generate hash embedding, normalize, search `IndexFlatIP`.
- **Output:** text, source, and similarity score.
- **Source:** `rag/retriever.py`, `rag/faiss_store/loan.index`, `rag/faiss_store/metadata.json`.

### 3.10 Deterministic embedding generator — `rag/embeddings.py`

- **Responsibility:** convert text to normalized 768-dimensional bag-of-hash-token vectors.
- **Input:** text.
- **Processing:** tokenization, BLAKE2b hashing, dimension modulo selection, L2 normalization in FAISS/ingestion.
- **Output:** `float32` NumPy vectors.
- **Source:** `rag/embeddings.py`.

### 3.11 Knowledge ingestion — `rag/injest.py`

- **Responsibility:** build FAISS artifacts from Markdown/text files.
- **Input:** files under `rag/knowledge_base/`.
- **Processing:** chunking, hash embeddings, `IndexFlatIP`, artifact writes.
- **Output:** `rag/faiss_store/loan.index` and `metadata.json`.
- **Source:** `rag/injest.py`, `rag/chunking.py`.

### 3.12 Browser/static deployment artifact

- **Responsibility:** serve compiled frontend through FastAPI when `frontend/dist` exists.
- **Input:** Vite build artifact.
- **Processing:** FastAPI `StaticFiles` mount at `/`.
- **Output:** HTML, CSS, JavaScript, and public assets.
- **Source:** `app/main.py:514-518`, `Dockerfile`.

### 3.13 Component relationship diagram

```mermaid
flowchart TB
    subgraph Frontend[Frontend - React]
        APP[App.tsx]
        MIC[Microphone capture]
        FVAD[Fallback VAD]
        WS[Voice and TTS WebSockets]
        PB[Audio playback]
    end
    subgraph Backend[Backend - FastAPI]
        MAIN[app/main.py]
        CFG[app/config.py]
        SPEECH[app/speech.py]
        VAD[PipecatVADSession]
        TTS[StreamingAzureTTS]
        CHAIN[rag/chain.py]
        RET[rag/retriever.py]
    end
    subgraph Storage[Local storage]
        KB[knowledge_base/*.md]
        IDX[(FAISS index)]
        META[metadata.json]
    end
    subgraph Providers[Azure]
        AOAI[Azure OpenAI]
        ASR[Azure Speech]
    end
    APP --> MIC
    APP --> FVAD
    APP --> WS
    APP --> PB
    WS --> MAIN
    MAIN --> CFG
    MAIN --> SPEECH
    MAIN --> CHAIN
    SPEECH --> VAD
    SPEECH --> TTS
    CHAIN --> RET
    RET --> IDX
    RET --> META
    KB -. ingestion .-> IDX
    CHAIN --> AOAI
    TTS --> ASR
    SPEECH --> ASR
```

---

## 4. End-to-End System Data Flow

```mermaid
sequenceDiagram
    actor User
    participant Browser as React App
    participant Voice as /ws/voice
    participant VAD as Pipecat Silero VAD
    participant STT as Azure Speech STT
    participant Chat as POST /api/chat
    participant RAG as FAISS + Azure OpenAI
    participant TTS as /ws/tts
    participant Speech as Azure Speech / Pipecat

    User->>Browser: Tap Start / grant microphone
    Browser->>Voice: Open WebSocket
    Voice-->>Browser: ready / vad=pipecat-silero
    Browser->>Voice: Binary 16 kHz PCM frames
    Voice->>VAD: InputAudioRawFrame
    VAD-->>Voice: speech_started / interruption / idle
    VAD-->>Voice: utterance (after stop/cap)
    Voice->>STT: Mono 16 kHz PCM
    STT->>Speech: recognize_once_async
    Speech-->>STT: recognized text
    STT-->>Voice: transcript text
    Voice-->>Browser: transcript text
    Browser->>Chat: conversation messages
    Chat->>RAG: classify and/or retrieve
    RAG-->>Chat: grounded answer or None
    Chat-->>Browser: {reply}
    Browser->>TTS: speak(text, generation)
    TTS->>Speech: TTSSpeakFrame / Azure SDK
    Speech-->>TTS: 24 kHz PCM chunks
    TTS-->>Browser: 4-byte generation + PCM
    Browser-->>User: Audio playback

    User->>Browser: Speech during assistant playback
    Browser->>Voice: Existing server VAD or fallback detects speech
    Browser->>TTS: cancel(generation)
    TTS-->>Browser: stop(discarded_chunks)
    Browser-->>User: Stop/suppress scheduled playback
```

### 4.1 Session start

1. The user taps **Start conversation**.
2. The browser creates a playback `AudioContext` to preserve browser user activation.
3. The browser requests a microphone stream and 30-second permission timeout.
4. The browser opens `/ws/voice`.
5. If `/ws/voice` becomes ready within 15 seconds, server VAD is used.
6. Otherwise, it closes that voice socket and uses browser fallback segmentation.
7. The browser requests `POST /api/chat` with an empty message array.
8. Azure OpenAI generates the greeting through `SYSTEM_PROMPT`.
9. The greeting is played through `/ws/tts`, with `/api/speech` fallback on streaming failure.

### 4.2 Server VAD utterance

1. The browser resamples capture blocks to 16 kHz.
2. PCM frames are sent as binary WebSocket data to `/ws/voice`.
3. Pipecat Silero VAD evaluates 250 ms start confirmation and 450 ms stop confirmation.
4. `VoiceActivityCollector` keeps 250 ms pre-roll and caps utterances at 20 seconds.
5. After at least 250 ms of collected speech, completed PCM is trimmed and sent to Azure one-shot STT.
6. `recognized text` is emitted as a `transcript` event.

### 4.3 Browser fallback utterance

1. If voice WebSocket VAD is unavailable, the browser processes microphone blocks locally.
2. It calculates RMS, adaptive noise floor, and a 0.8-second silence interval.
3. Completed utterances are sent to `POST /api/transcribe` as `application/octet-stream`.
4. Recognized text follows the normal chat and TTS flow.

### 4.4 Chat and RAG processing

1. The frontend appends the recognized user text to its local conversation array.
2. `POST /api/chat` validates that the final message is from the user.
3. Azure classifier returns `CONVERSATION`, `PERSONAL_LOAN_QUERY`, or `OTHER_QUERY`.
4. Only `PERSONAL_LOAN_QUERY` enters RAG retrieval.
5. Retrieval loads the two current FAISS records and returns up to three chunks.
6. Retrieval is accepted only when the top score is greater than zero.
7. Azure generates a concise answer from the retrieved context only.
8. If it returns `NO_SUPPORTED_ANSWER`, the implementation returns a team-contact fallback sentence.
9. `CONVERSATION` and `OTHER_QUERY` proceed to the normal Azure OpenAI call.

### 4.5 TTS and output

1. The frontend sends text and a numeric generation ID to `/ws/tts`.
2. Region-based deployment uses the streaming Pipecat Azure TTS pipeline.
3. Custom endpoint deployment synthesizes PCM through Azure SDK and sends it in 8188-byte chunks.
4. Each binary frame begins with a 4-byte big-endian generation ID.
5. The browser validates generation, creates 24 kHz audio buffers, and schedules them sequentially.
6. A `done` frame is followed by completion only after queued audio sources finish.

---

## 5. API and Communication Architecture

### REST API reference

| Endpoint | Method | Purpose | Request | Response | Source |
|---|---|---|---|---|---|
| `/healthz` | GET | Liveness probe | None | `{"status":"ok"}` | `app/main.py` |
| `/readyz` | GET | Configuration readiness | None | `{"status":"ready"}` or HTTP 503 detail | `app/main.py` |
| `/api/chat` | POST | Intent routing, RAG, Azure chat | `{"messages":[{"role":"user","content":"..."}]}` | `{"reply":"..."}`; response model declares only `reply` | `app/main.py`, `frontend/src/App.tsx` |
| `/api/speech` | POST | REST TTS fallback | `{"text":"..."}` | MP3 or WAV binary audio | `app/main.py`, `app/speech.py` |
| `/api/transcribe` | POST | Browser-fallback REST STT | Raw 16 kHz 16-bit PCM; `application/octet-stream` | `{"text":"..."}` | `app/main.py`, `app/speech.py` |

### Chat request constraints

- `messages` maximum: 24 entries.
- Message roles: `user` or `assistant`.
- Content: 1–4000 characters.
- The final message must have role `user`.
- Empty `messages` is valid for the initial greeting request.

### Chat implementation note

`ChatResponse` defines only `reply`. The implementation constructs `end_call=False` and some extra-field responses in RAG branches, but Pydantic filters extra fields. The frontend accepts an optional `end_call` but the current API response does not reliably provide it.

### `/ws/voice` protocol

**Binary frames from browser:**

- Mono, 16 kHz, signed 16-bit little-endian PCM.
- Maximum 64 KB per frame.
- Odd-byte frames or frames above the limit close the connection.

**Text frames from browser:**

- `{"type":"assistant_speaking","speaking":true|false}`
- `{"type":"end_session"}`

**Server JSON events:**

- `{"type":"ready","vad":"pipecat-silero"}`
- `{"type":"speech_started","detected_at":...}`
- `{"type":"interruption","detected_at":...}`
- `{"type":"idle","detected_at":...}`
- `{"type":"transcript","text":"..."}`
- `{"type":"error","message":"..."}`

### `/ws/tts` protocol

**Browser text commands:**

- `{"type":"speak","text":"...","generation":1}`
- `{"type":"cancel","generation":1,"vad_detected_at":...}`
- `{"type":"stop","generation":1}`

**Server JSON and binary events:**

- `{"type":"ready"}`
- 4-byte unsigned big-endian generation ID + mono 24 kHz signed 16-bit PCM.
- `{"type":"done","generation":1}`
- `{"type":"stop","generation":1,"discarded_chunks":N}`
- `{"type":"error","generation":1,"message":"..."}`

### Internal and external communication

- Browser to backend: Fetch and native WebSocket over HTTP/HTTPS and WS/WSS.
- Backend to Azure OpenAI: `AsyncAzureOpenAI` SDK over HTTPS.
- Backend to Azure Speech: Azure Speech SDK and Pipecat Azure TTS service.
- RAG: in-process Python calls plus local FAISS file access.
- No WebRTC transport or ICE/TURN negotiation is implemented.
- No RTVI protocol or RTVI client dependency is implemented.

---

## 6. AI and Voice Processing Architecture

```mermaid
flowchart TD
    MIC[Browser Microphone] --> RES[Resample to 16 kHz PCM]
    RES -->|server available| VW[/ws/voice]
    RES -->|server unavailable| BV[Browser adaptive VAD]

    VW --> SV[Pipecat Silero VAD]
    SV -->|250 ms pre-roll / 20 s cap| UTT[Completed utterance]
    BV -->|0.8 s silence / 20 s cap| UTT

    UTT --> STT[Azure Speech SDK one-shot STT]
    STT --> TXT[Recognized Hindi text]
    TXT --> CLS[Azure OpenAI message classifier]
    CLS -->|PERSONAL_LOAN_QUERY| RET[FAISS top-3 retrieval]
    CLS -->|CONVERSATION / OTHER_QUERY| CHAT[Azure OpenAI chat]
    RET --> GRND[Grounded Azure OpenAI answer]
    GRND --> ANSWER[Reply text]
    CHAT --> ANSWER

    ANSWER -->|streaming| TW[/ws/tts]
    ANSWER -->|fallback| REST[/api/speech]
    TW --> WSPEAK[Pipecat or Azure SDK TTS]
    REST --> WSK[MP3 or WAV]
    WSPEAK --> PCM[24 kHz mono 16-bit PCM]
    PCM --> PLAY[Browser AudioContext playback]
    WSK --> PLAY

    VADINT[Speech-start or interruption event] --> STOP[Stop sources / cancel generation]
```

### 6.1 Audio input

The frontend requests echo cancellation, noise suppression, and automatic gain control. `ScriptProcessorNode` reads input blocks and converts averaged/resampled samples into little-endian signed 16-bit PCM.

### 6.2 VAD

The server VAD uses Pipecat `SileroVADAnalyzer` with:

- Confidence: 0.7
- Start confirmation: 250 ms
- Stop confirmation: 450 ms
- Minimum volume: 0.6
- 16 kHz mono audio
- 250 ms pre-roll
- 250 ms minimum utterance
- 20-second maximum utterance

The browser fallback activates when `/ws/voice` is not ready within 15 seconds. It uses RMS thresholding, a 95%/5% adaptive noise floor, 0.8-second silence detection, and a 20-second maximum.

### 6.3 STT

Azure Speech SDK performs **one-shot recognition**, not streaming recognition. It is configured for Hindi (`hi-IN`) and receives pushed 16 kHz 16-bit PCM. Leading/trailing silence is trimmed with a threshold of 400 and 1000 ms padding before recognition.

### 6.4 Intent and conversation processing

`rag/chain.py` asks Azure OpenAI to classify the latest message. General personal-loan questions enter RAG; conversation and unrelated/financial detail questions fall through to normal chat. `SYSTEM_PROMPT` requests Hinglish, short conversational answers and decline handling.

### 6.5 RAG

The knowledge base is `rag/knowledge_base/personal_loan.md`. It is chunked and embedded locally into a 768-dimensional BLAKE2b hash-Bag-of-Words representation and stored in `loan.index`. Retrieval uses cosine-like inner product and no neural embedding model.

### 6.6 LLM behavior

- General chat: `temperature=0.3`, `max_tokens=120`.
- Classification: `temperature=0`, `max_tokens=100`.
- Grounded answer: `temperature=0`, `max_tokens=160`.
- Azure deployment is configured by `AZURE_OPENAI_DEPLOYMENT`.

### 6.7 TTS

- **Custom Azure Speech endpoint:** endpoint-based Azure SDK synthesizes raw 24 kHz mono 16-bit PCM and sends 8188-byte chunks.
- **Region-based Azure Speech:** Pipecat Azure TTS streams 24 kHz PCM through `StreamingAzureTTS`.
- **REST fallback:** custom endpoint returns MP3; region-based fallback returns WAV.

### 6.8 Interruption handling

Server-side VAD emits `interruption` only while `assistant_speaking` is true. The frontend stops active and scheduled audio sources and sends a generation-specific cancel command. The backend increments or invalidates the TTS generation, broadcasts Pipecat interruption where available, discards queued PCM, and sends a `stop` event.

The browser fallback requires approximately 0.5 seconds of speech-like audio, RMS threshold, zero-crossing constraints, and tolerates 120 ms gaps before stopping assistant playback.

### 6.9 Turn, idle, and audio buffering management

- Idle timeout: 8 seconds in `PipecatVADSession`.
- Idle timer pauses during assistant playback and detected speech.
- One idle event is emitted per idle state and rearmed after activity.
- Browser playback schedules chunks sequentially in `AudioContext`.
- TTS binary generations reject stale delayed chunks.

No turn tracking or RTVI turn-tracking processor is enabled; Pipecat pipelines set `enable_rtvi=False` and `enable_turn_tracking=False`.

---

## 7. State and Conversation Management

### 7.1 Session creation

A browser session begins at the Start button. It has no server-issued session ID or server-side conversation record. The voice and TTS sockets are independent resources tied to the browser connection.

### 7.2 Frontend state

React state tracks session status, mute status, errors, and visible messages. Refs track:

- Microphone stream and audio nodes.
- Voice and TTS sockets.
- Playback context and sources.
- Assistant-speaking, busy, active, and muted flags.
- Conversation history.
- Utterance buffers and noise floor.
- Interruption candidate buffers.
- TTS pending speech and generation ID.

### 7.3 Conversation state

Recognized user text is appended to `conversationRef`. Assistant replies are appended as assistant messages. Chat requests include up to the browser-maintained history, while API validation limits each request to 24 entries.

No transcript, audio, or conversation history is persisted.

### 7.4 Server state

FastAPI retains settings and the Azure OpenAI client. Region-based TTS may retain one persistent Pipecat pipeline during application lifespan. Each `/ws/voice` has a separate VAD session and each `/ws/tts` has a separate streaming TTS session.

### 7.5 State transitions

Verified frontend states:

- `idle`
- `requesting-mic`
- `connecting`
- `starting-assistant`
- `connected`
- `disconnecting`
- `ended`
- `error`

No server-side state machine is maintained for the overall call. VAD and TTS sessions maintain their own in-memory state.

### 7.6 Conversation contracts not implemented

The README and tests describe unsupported-question counts and end-call behavior, but the current `ChatRequest`/`ChatResponse` implementation does not contain `out_of_context_count` or `end_call`. The actual RAG fallback also does not implement the first-three/fourth-close sequence. These details are therefore not current implementation behavior.

---

## 8. Error Handling and Observability

### Existing error handling

- Azure OpenAI failures return HTTP 502 with provider-specific credential/deployment detail.
- Azure Speech TTS/STT failures return HTTP 502.
- `/api/transcribe` validates content type, content length, body emptiness, and 16-bit sample alignment.
- Voice frames enforce size and 16-bit alignment and close invalid sockets.
- TTS generation IDs reject out-of-range, boolean, and non-integer values.
- TTS websocket failures can trigger `/api/speech` browser fallback.
- VAD websocket failures trigger browser fallback after 15 seconds or connection failure.
- WebSocket cleanup cancels tasks and closes Pipecat sessions.
- TTS interruption has a 4-second backend limit and 3-second Pipecat broadcast limit.

### Existing logging and timing

Loguru and Python logging provide:

- Provider errors.
- TTS cancellation latency.
- VAD-to-TTS stop latency.
- Browser playback stop latency through `console.info`.
- Discarded/stale chunk counts.
- VAD speech, interruption, and idle events.

### Existing probes

- `/healthz` reports process liveness only.
- `/readyz` validates required configuration.
- Docker Compose healthchecks call `/healthz`.

### Missing capabilities

- No Prometheus/OpenTelemetry metrics package or export endpoint.
- No distributed tracing or correlation IDs.
- No persistent structured event/audit store.
- No STT, RAG, or TTS latency SLO dashboards.
- No alert rules or production log aggregation.
- No retry policy for STT/LLM/TTS providers.
- No circuit breaker or provider fallback for Azure OpenAI chat.
- No server-side call analytics or quality/evaluation dataset.

---

## 9. Security Architecture

### Credential handling

Credentials are read from environment variables and loaded with `python-dotenv`. `.env` is ignored by Git. Azure Speech and Azure OpenAI credentials are stored separately.

Relevant variables are:

- `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` or `OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION`
- `AZURE_SPEECH_KEY`, `AZURE_SPEECH_REGION` or `AZURE_SPEECH_ENDPOINT`, `AZURE_SPEECH_VOICE`
- `ALLOWED_ORIGINS`, `LOG_LEVEL`

### Communication

- CORS allows configured origins and disables credentials.
- Development uses HTTP/WS on localhost and Vite proxying.
- The README requires HTTPS/WSS outside localhost for microphone access and deployment.
- The application does not terminate TLS itself.

### Authentication and authorization

- No authentication mechanism is implemented.
- No authorization or role model exists.
- REST and WebSocket endpoints can be invoked by any reachable client.
- No WebSocket origin validation, API key client authentication, or session token is implemented.

### Sensitive data

- `.env` contains credentials and must not be committed.
- The README states that audio/transcripts/conversation history are not persisted.
- Provider prompts and logs do not intentionally include raw audio or transcript data.
- Browser maintains conversation text in memory and sends it to the backend.

### Security weaknesses

- Public/unprotected service endpoints if deployed directly.
- No TLS termination in Docker Compose.
- No rate limiting or request quotas.
- No server-side session binding or replay protection.
- No voice biometric/speaker verification.
- CORS does not protect WebSockets and is not a substitute for authentication.
- Container runs as the image default user and Docker Compose has no resource limits.

---

## 10. Deployment Architecture

```mermaid
flowchart TB
    DEV[Developer]

    subgraph Local[Local Development]
        VITE[Vite :5173]
        UV[Uvicorn :8000]
        DIST[Optional frontend/dist]
    end

    subgraph Docker[Docker Compose]
        IMG[voicebot image]
        C[FastAPI/Uvicorn container\n0.0.0.0:8000]
        HC[/healthz healthcheck/]
    end

    subgraph External[External Services]
        AOAI[Azure OpenAI]
        AS[Azure Speech]
    end

    DEV --> VITE
    VITE -->|/api, /ws, health proxies| UV
    UV --> AOAI
    UV --> AS

    IMG --> C
    C --> AOAI
    C --> AS
    C --> HC
```

### Dockerfile

- Stage 1: `node:22-alpine`.
- Runs `npm ci` and `npm run build`.
- Stage 2: `python:3.11-slim`.
- Installs `requirements.txt`.
- Copies `app/`, `rag/`, and built `frontend/dist`.
- Exposes port 8000.
- Starts Uvicorn on `0.0.0.0:8000` with proxy headers.

### Docker Compose

- Builds the repository Dockerfile.
- Reads environment values through `env_file: .env`.
- Maps `8000:8000`.
- Restarts unless stopped.
- Healthchecks `/healthz` every 30 seconds with 3-second timeout and 3 retries.

### Missing deployment infrastructure

- No reverse proxy or TLS configuration.
- No Kubernetes, Helm, Terraform, or cloud orchestration.
- No separate database/cache.
- No volume mounts or persistent service storage.
- No scaling configuration, load balancer, or autoscaling.
- No container resource limits.
- No secret manager integration.

Proposed production infrastructure is outside the current implementation and is not represented as implemented.

---

## 11. Technology Stack

| Technology | Purpose | Actual Usage | Relevant Files |
|---|---|---|---|
| React 18 | Browser UI | State and voice session UI | `frontend/src/App.tsx`, `frontend/src/main.tsx` |
| TypeScript 5.7 | Frontend type safety | React source and build | `frontend/tsconfig.json`, `frontend/package.json` |
| Vite 6 | Frontend development/build | Dev server, proxy, production build | `frontend/vite.config.ts` |
| Lucide React | Icons | Interface icons | `frontend/src/App.tsx` |
| FastAPI | Backend HTTP/WebSocket server | REST, WebSockets, lifespan, static files | `app/main.py` |
| Uvicorn | ASGI server | Runs the FastAPI app | `Dockerfile`, `bot.py`, README |
| Pydantic/FastAPI | Request/response validation | Chat, speech, transcription models | `app/main.py` |
| Azure OpenAI SDK | Chat/completion | Classification, general chat, grounded RAG answers | `app/main.py`, `rag/chain.py` |
| Azure Speech SDK | Speech recognition/synthesis | One-shot STT and endpoint TTS | `app/speech.py` |
| Pipecat 0.0.108 | VAD/TTS pipeline | Silero VAD, Azure TTS, pipeline task/runner | `app/speech.py` |
| Silero VAD | Voice activity detection | Server-side utterance segmentation | `app/speech.py` |
| FAISS CPU | Vector search | Inner-product search over local index | `rag/retriever.py` |
| NumPy | Embeddings/audio array operations | Hash vectors and PCM silence trimming | `rag/embeddings.py`, `app/speech.py` |
| python-dotenv | Environment loading | `.env` import | `app/config.py` |
| Loguru | Logging | Backend and TTS/VAD logs | `app/main.py`, `app/speech.py` |
| Web Audio API | Browser microphone/playback | Capture and PCM playback | `frontend/src/App.tsx` |
| Native WebSocket | Live browser/server transport | Voice and TTS sockets | `frontend/src/App.tsx`, `app/main.py` |
| Docker / Compose | Container packaging/deployment | Multi-stage image and service | `Dockerfile`, `docker-compose.yml` |
| pytest/httpx | Automated tests | Health, RAG, Pipecat, and voice tests | `tests/`, `requirements-dev.txt` |

Dependencies declared but not directly imported: `websockets` is in Python requirements. Pydantic is used indirectly through FastAPI. Azure Speech SDK is used directly but is obtained through the configured dependency environment/Pipecat extra rather than explicitly listed in `requirements.txt`.

---

## 12. Project Directory Structure

```text
intentBot/
├── app/
│   ├── config.py                  # Environment configuration and validation
│   ├── main.py                    # FastAPI app, routes, WebSockets, lifecycle
│   ├── prompts.py                 # System prompt for assistant behavior
│   ├── speech.py                  # Azure Speech, Pipecat VAD/TTS
│   └── __init__.py
├── rag/
│   ├── chain.py                   # Classification and grounded answer generation
│   ├── retriever.py               # FAISS retrieval
│   ├── embeddings.py              # 768-dimensional hash embeddings
│   ├── chunking.py                # Text chunking
│   ├── injest.py                  # FAISS ingestion utility
│   ├── knowledge_base/
│   │   └── personal_loan.md
│   └── faiss_store/
│       ├── loan.index
│       └── metadata.json
├── frontend/
│   ├── src/
│   │   ├── App.tsx                # UI and complete voice state machine
│   │   ├── main.tsx               # React entry point
│   │   └── styles.css
│   ├── public/                    # Brand asset
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.ts             # Dev proxy configuration
├── tests/
│   ├── test_health.py
│   ├── test_pipecat_voice.py
│   └── test_rag_chain.py
├── Dockerfile
├── docker-compose.yml
├── bot.py                         # Direct Uvicorn compatibility launcher
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

---

## 13. Limitations and Future Improvements

### Verified existing limitations

| Area | Verified limitation | Impact |
|---|---|---|
| Conversation state | No unsupported-question counter or server session | README/test end-call behavior is not implemented in API code |
| API response schema | `ChatResponse` declares only `reply` | `end_call` and other extra fields are filtered |
| Prompt behavior | Prompt says two follow-ups in source, README/test contracts differ | Decline behavior is model-dependent |
| RAG | Deterministic hash BOW embeddings | Semantic retrieval quality is limited |
| RAG retrieval | Top score only; no relevance threshold beyond `>0` | Weak matches may be accepted |
| RAG indexing | Prebuilt index; startup does not rebuild it | Knowledge changes require manual ingestion |
| STT | Azure one-shot recognition; browser sends VAD segments | Not true streaming STT |
| Frontend capture | Deprecated `ScriptProcessorNode` | Modern AudioWorklet migration may improve lifecycle/performance |
| Voice state | Busy/generation state distributed in refs | Race possibilities across reconnect, interruption, fallback, and transcript processing |
| TTS | Custom endpoint performs synthesis before chunk emission | No true synthesis streaming on endpoint mode |
| Speech | No speaker identification | Echo/noise controls do not isolate a specific speaker |
| Security | No authentication or authorization | Any reachable client can call protected external-service-backed routes |
| Deployment | No TLS/reverse proxy in Compose | Production requires external HTTPS/WSS termination |
| Persistence | No database or conversation/audio storage | No session history, audit, or recovery |
| Metrics | Only logs and latency timing | No persistent metrics, traces, dashboards, or SLO tracking |
| Testing | Several tests describe stale contracts | Tests may not validate current API behavior |
| Dependencies | Azure Speech SDK not explicitly declared directly | Clean-environment reproducibility risk |
| Scalability | Separate in-memory per-socket sessions | Horizontal scaling needs sticky sessions and architecture changes |
| Operations | No secrets manager or resource limits | Production hardening is incomplete |

### Suggested improvements

1. Unify `ChatRequest`/`ChatResponse` with session-scoped unsupported count and `end_call` fields.
2. Align prompt, README, and test contracts.
3. Use an external evaluator dataset and semantic embeddings for RAG.
4. Rebuild the FAISS index as part of ingestion/release automation.
5. Replace `ScriptProcessorNode` with `AudioWorklet` for browser capture.
6. Add an explicit server session state machine and session ID.
7. Add authentication, authorization, per-client rate limiting, and WebSocket origin validation.
8. Add reverse proxy/TLS, secret manager, resource limits, and non-root container execution.
9. Add OpenTelemetry/Prometheus or Azure Application Insights metrics and tracing.
10. Add provider retry/circuit-breaker policies and timeout budgets.
11. Standardize TTS/STT response contracts and generation handling.
12. Add a stale-test cleanup and end-to-end voice scenario suite.

These improvements are proposals only; none is identified as implemented unless stated above.

---

## 14. Verification and Unverified Details

### Source files inspected

- `app/main.py`
- `app/config.py`
- `app/prompts.py`
- `app/speech.py`
- `rag/chain.py`
- `rag/retriever.py`
- `rag/embeddings.py`
- `rag/chunking.py`
- `rag/injest.py`
- `rag/faiss_store/metadata.json`
- `rag/knowledge_base/personal_loan.md`
- `frontend/src/App.tsx`
- `frontend/src/main.tsx`
- `frontend/src/styles.css`
- `frontend/vite.config.ts`
- `frontend/package.json`
- `requirements.txt`
- `requirements-dev.txt`
- `Dockerfile`
- `docker-compose.yml`
- `bot.py`
- `.env.example`
- `.gitignore`
- `README.md`
- `tests/test_health.py`
- `tests/test_pipecat_voice.py`
- `tests/test_rag_chain.py`

### Assumptions and unverified details

- No cloud hosting, reverse proxy, load balancer, Kubernetes, or TLS infrastructure is identified; only local Docker/Compose deployment is verified.
- Azure resource regions, actual deployed model names, and secret values were not inspected or disclosed.
- No live external-provider tests were performed.
- No browser compatibility or network-latency measurements were performed.
- No database schema or conversation audit storage exists in the repository.
- No RTVI transport, WebRTC transport, or telephony integration was identified.
- Test files contain stale or contradictory API contracts; implementation source takes precedence in this document.
