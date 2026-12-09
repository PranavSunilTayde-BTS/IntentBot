# Bajaj Markets Voice Assistant

A browser voice assistant with a FastAPI Azure OpenAI chat endpoint, Azure Speech recognition and synthesis, and a React interface. The browser captures microphone audio and sends short PCM utterances to the backend for Azure Speech SDK one-shot recognition. Recognized text is sent to Azure OpenAI, and assistant audio is generated server-side by Azure Speech. There is no WebRTC ICE/UDP/TURN negotiation.

## Project layout

- `app/config.py` — environment configuration and startup validation.
- `app/prompts.py` — assistant behavior instructions.
- `app/main.py` — FastAPI health/readiness, Azure OpenAI chat, RAG, and Azure Speech endpoints.
- `app/speech.py` — Azure Speech SDK one-shot STT and Pipecat/SDK TTS integrations.
- `rag/` — Personal-loan knowledge base, FAISS retrieval, and grounded answer generation.
- `frontend/` — React + TypeScript voice UI.
- `tests/` — API readiness, Azure configuration, chat, transcription, and synthesis checks.

## Local development

1. Copy `.env.example` to `.env`. Set `OPENAI_API_KEY` (or `AZURE_OPENAI_API_KEY`) for Azure OpenAI chat. For Azure Speech, set `AZURE_SPEECH_KEY` and either the matching `AZURE_SPEECH_REGION` or `AZURE_SPEECH_ENDPOINT` from the same Speech resource. Prefer the resource base URL shown in Azure Portal, such as `https://<resource-name>.cognitiveservices.azure.com/`; the app also accepts the standard `/tts/cognitiveservices/websocket/v1` suffix. One-shot STT uses Azure Speech SDK with the matching endpoint or region and closes its PCM input stream to finalize each utterance. With a custom endpoint, streaming WebSocket TTS also uses endpoint-based Speech configuration; without one, it uses the matching region. Endpoint-based WebSocket TTS sends PCM audio in chunks after Azure completes synthesis, while region-based Pipecat TTS streams audio as it is generated. Azure Speech credentials are separate from Azure OpenAI credentials. Never commit `.env`.
2. Install Python dependencies from `requirements.txt` (use Python 3.10+).
3. Start the backend with `uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`.
4. In another terminal, run `npm install` and `npm run dev` from `frontend/`, then open `http://127.0.0.1:5173`.
5. Grant microphone permission. The browser requires HTTPS outside `localhost`.

The Vite development server proxies API requests to FastAPI. To serve the UI from FastAPI, run `npm run build` in `frontend/`; FastAPI serves the generated `frontend/dist` directory when present.

## Tests and production build

- Install test dependencies with `pip install -r requirements-dev.txt`, then run `pytest`.
- Build and run the container with Docker Compose after creating `.env`.
- `GET /healthz` is a liveness probe; `GET /readyz` checks required Azure OpenAI and Azure Speech configuration.
- Terminate TLS at a trusted reverse proxy and use HTTPS/WSS for microphone access outside localhost.
- API keys stay on the backend. Microphone audio is sent to the backend and Azure Speech for transcription; recognized text is sent to Azure OpenAI. The app does not persist audio or conversation history.

## Voice pipeline

Browser microphone → mono 16 kHz signed 16-bit PCM over `/ws/voice` → Pipecat Silero VAD segments utterances → Azure Speech SDK one-shot STT → Azure OpenAI intent routing → FAISS personal-loan knowledge retrieval and grounded Azure OpenAI answer (for questions) → streaming Azure Speech/Pipecat TTS over `/ws/tts` → browser audio playback. VAD utterances are limited to 20 seconds. If the VAD WebSocket cannot be established, the browser falls back to its local silence-based segmenter and `/api/transcribe`. Azure OpenAI and Azure Speech use separate resource credentials. The app does not store audio or conversation history.

Pipecat Silero VAD detects speech start and stop on the server while the assistant is speaking. After 8 seconds without customer speech, Pipecat emits one idle event and the browser plays a gentle “Are you still there?” prompt; the idle timer pauses during assistant playback and rearms when customer speech is detected. On speech start, the VAD session emits an interruption event; the browser immediately stops active and scheduled playback and sends a generation-specific cancel command over `/ws/tts`. The separate Pipecat TTS pipeline uses Pipecat's public interruption broadcast API, discards queued audio, and cancels the active response. TTS binary frames carry a 4-byte response-generation header so the browser can ignore delayed audio from an interrupted response. Interruption logs include VAD-to-TTS cancellation time, browser playback-stop time, and discarded/stale chunk counts; they do not include customer audio or transcripts. The VAD collector retains 250 ms of pre-roll and caps each utterance at 20 seconds. If Pipecat VAD is unavailable, the browser fallback uses an adaptive ambient-noise threshold; interruption requires at least 0.5 seconds of speech-like audio above a minimum level and the adaptive noise threshold, tolerating gaps up to 0.12 seconds. Echo cancellation and noise suppression are requested where supported. These measures reduce false triggers from room noise and speaker echo, but do not identify a particular speaker or isolate one voice from other people. For best results, use a close-talk headset microphone in a quiet environment; strict speaker-only capture requires separate speaker verification.

The assistant may make one gentle follow-up offer after a mild initial decline. It must accept a second decline, a clear refusal, or a request not to be contacted without pitching again.

For questions that cannot be answered from the loan knowledge base, the assistant says exactly “Sorry, I don't have that information available.” for the first three unsupported questions in a voice session. On the fourth, it gives a brief closing and ends the browser voice session after speaking it. Conversational replies such as yes/no, greetings, and refusals do not count as unsupported questions.