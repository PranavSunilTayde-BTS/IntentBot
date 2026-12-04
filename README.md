# Bajaj Markets Voice Assistant

A browser voice assistant with a FastAPI Azure OpenAI chat endpoint, Azure Speech synthesis through Pipecat, and a React interface. Browser speech recognition captures customer speech; recognized text is sent to Azure OpenAI. Assistant audio is generated server-side by Azure Speech. There is no WebRTC ICE/UDP/TURN negotiation.

## Project layout

- `app/config.py` — environment configuration and startup validation.
- `app/prompts.py` — assistant behavior instructions.
- `app/main.py` — FastAPI health/readiness, Azure OpenAI chat, and Azure Speech endpoints.
- `app/speech.py` — A one-shot Pipecat pipeline using the official Azure Speech TTS service.
- `frontend/` — React + TypeScript voice UI.
- `tests/` — API readiness, Azure configuration, and chat endpoint checks.

## Local development

1. Copy `.env.example` to `.env`. Set `OPENAI_API_KEY` (or `AZURE_OPENAI_API_KEY`) for Azure OpenAI chat. Set `AZURE_SPEECH_KEY` and the Speech resource's region, for example `eastus`. They are Azure Speech resource credentials, separate from the Azure OpenAI resource. Never commit `.env`.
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
- API keys stay on the backend. Transcript data is displayed in the browser and is not persisted by this application.

## Voice pipeline

Browser microphone → browser speech recognition → Azure OpenAI chat → Pipecat Azure Speech TTS → browser audio playback. Azure OpenAI and Azure Speech use separate resource credentials. Browser speech recognition may use the browser vendor's speech service. The app does not store conversation history.