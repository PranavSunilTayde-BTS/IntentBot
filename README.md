# Bajaj Markets Voice Assistant

A browser voice assistant with a FastAPI Azure OpenAI chat endpoint, Azure Speech recognition and synthesis, and a React interface. The browser captures microphone audio and sends complete PCM utterances to the backend for Azure Speech one-shot recognition. Recognized text is sent to Azure OpenAI, and assistant audio is generated server-side by Azure Speech. There is no WebRTC ICE/UDP/TURN negotiation.

## Project layout

- `app/config.py` — environment configuration and startup validation.
- `app/prompts.py` — assistant behavior instructions.
- `app/main.py` — FastAPI health/readiness, Azure OpenAI chat, RAG, and Azure Speech endpoints.
- `app/speech.py` — Azure Speech one-shot STT and Pipecat/SDK TTS integrations.
- `rag/pipecat_tools.py` — Pipecat Azure LLM function call for searching the loan knowledge base.
- `rag/` — Personal-loan knowledge base, FAISS retrieval, and grounded answer generation.
- `frontend/` — React + TypeScript voice UI.
- `tests/` — API readiness, Azure configuration, chat, transcription, and synthesis checks.

## Local development

1. Copy `.env.example` to `.env`. Set `OPENAI_API_KEY` (or `AZURE_OPENAI_API_KEY`) for Azure OpenAI chat. For Azure Speech, set `AZURE_SPEECH_KEY` and either the matching `AZURE_SPEECH_REGION` or `AZURE_SPEECH_ENDPOINT` from the same Speech resource. Prefer the resource base URL shown in Azure Portal, such as `https://<resource-name>.cognitiveservices.azure.com/`; the app also accepts the standard `/tts/cognitiveservices/websocket/v1` suffix. The backend uses Azure Speech one-shot recognition for each complete mono 16 kHz PCM utterance. This matches the browser's utterance-based HTTP API; Pipecat's Azure STT service uses continuous recognition and is intended for a live streaming pipeline. With a custom endpoint, streaming WebSocket TTS also uses endpoint-based Speech configuration; without one, it uses the matching region. Endpoint-based WebSocket TTS sends PCM audio in chunks after Azure completes synthesis, while region-based Pipecat TTS streams audio as it is generated. Azure Speech credentials are separate from Azure OpenAI credentials. Never commit `.env`.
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

Browser microphone → browser utterance detection → Azure Speech one-shot STT → Azure OpenAI intent routing → Pipecat Azure LLM knowledge-search function → FAISS personal-loan retrieval and grounded Azure OpenAI answer → Azure Speech SDK or Pipecat TTS → browser audio playback. Speech input is captured as mono 16 kHz signed 16-bit PCM, split into utterances after a short silence, and limited to 20 seconds per utterance. Azure OpenAI and Azure Speech use separate resource credentials. The app does not store audio or conversation history.

The browser uses an adaptive ambient-noise threshold for speech onset and continues monitoring the microphone during assistant playback. An interruption requires at least 0.5 seconds of speech-like audio above both a minimum level and the adaptive noise threshold; brief gaps up to 0.12 seconds are tolerated. The browser requests echo cancellation and noise suppression where supported, then cancels the active TTS WebSocket and submits the captured utterance for transcription. These measures reduce false triggers from room noise and speaker echo, but they do not identify a particular speaker or isolate one voice from other people. For the best results, use a close-talk headset microphone in a quiet environment; strict speaker-only capture requires a separate speaker-verification feature.

The assistant may make one gentle follow-up offer after a mild initial decline. It must accept a second decline, a clear refusal, or a request not to be contacted without pitching again.

Questions that cannot be answered from the loan knowledge base, including unrelated requests and personalized financial decisions, receive a personal-loan-only redirect for the first three occurrences. On the fourth, the assistant gives a closing and ends the browser voice session after speaking it. Conversational replies such as yes/no, greetings, and refusals do not count. The browser carries this counter in the chat request; it resets when a new voice session starts.

General questions about eligibility criteria or factors that affect interest rates are answered only from the loan knowledge base. The assistant does not provide a customer's exact rate, predict approval, or make an individual eligibility decision.