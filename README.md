# Bajaj Markets Voice Assistant

A browser voice assistant with a FastAPI Azure OpenAI chat endpoint, Azure Speech recognition and synthesis through Pipecat, and a React interface. The browser captures microphone audio and sends short PCM utterances to the backend for Azure Speech recognition. Recognized text is sent to Azure OpenAI, and assistant audio is generated server-side by Azure Speech. There is no WebRTC ICE/UDP/TURN negotiation.

## Project layout

- `app/config.py` — environment configuration and startup validation.
- `app/prompts.py` — assistant behavior instructions.
- `app/main.py` — FastAPI health/readiness, Azure OpenAI chat, RAG, and Azure Speech endpoints.
- `app/speech.py` — One-shot Pipecat pipelines using the official Azure Speech STT and TTS services.
- `rag/` — Personal-loan knowledge base, FAISS retrieval, and grounded answer generation.
- `frontend/` — React + TypeScript voice UI.
- `tests/` — API readiness, Azure configuration, chat, transcription, and synthesis checks.

## Local development

1. Copy `.env.example` to `.env`. Set `OPENAI_API_KEY` (or `AZURE_OPENAI_API_KEY`) for Azure OpenAI chat. For Azure Speech, set `AZURE_SPEECH_KEY` and either the matching `AZURE_SPEECH_REGION` or `AZURE_SPEECH_ENDPOINT` from the same Speech resource. Prefer the resource base URL shown in Azure Portal, such as `https://<resource-name>.cognitiveservices.azure.com/`; the app also accepts the standard `/tts/cognitiveservices/websocket/v1` suffix and normalizes it to the `wss://` base endpoint required by the Speech SDK. With a custom endpoint, the app uses the Azure Speech SDK for MP3 TTS and the Pipecat Azure STT service configured against that resource endpoint. Without a custom endpoint, the existing region-based Pipecat TTS/STT configuration is used. Azure Speech credentials are separate from Azure OpenAI credentials. Never commit `.env`.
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

Browser microphone → Pipecat Azure Speech STT → Azure OpenAI intent routing → FAISS personal-loan knowledge retrieval and grounded Azure OpenAI answer (for questions) → Pipecat Azure Speech TTS → browser audio playback. Speech input is captured as mono 16 kHz signed 16-bit PCM, split into utterances after a short silence, and limited to 20 seconds per utterance. Azure OpenAI and Azure Speech use separate resource credentials. The app does not store audio or conversation history.

The browser continues monitoring the microphone during assistant playback. A sustained voice-activity gate must detect at least 0.4 seconds of speech-like audio before interrupting playback; the browser requests echo cancellation and noise suppression where supported, then cancels the active TTS WebSocket and submits the captured utterance for transcription. These measures reduce false interruptions from room noise and speaker echo, but cannot eliminate them in every device or acoustic environment.

The assistant may make one gentle follow-up offer after a mild initial decline. It must accept a second decline, a clear refusal, or a request not to be contacted without pitching again.

For questions that cannot be answered from the loan knowledge base, the assistant says exactly “Sorry, I don't have that information available.” for the first three unsupported questions in a voice session. On the fourth, it gives a brief closing and ends the browser voice session after speaking it. Conversational replies such as yes/no, greetings, and refusals do not count as unsupported questions.