# Bajaj Markets Voice Assistant

A browser voice assistant with a FastAPI Azure OpenAI chat endpoint and React interface. The browser handles speech recognition and speech playback; only recognized conversation text is sent to Azure OpenAI. This removes the separate OpenAI STT/TTS key requirement and avoids WebRTC ICE/UDP/TURN negotiation.

## Project layout

- `app/config.py` — environment configuration and startup validation.
- `app/prompts.py` — assistant behavior instructions.
- `app/main.py` — FastAPI health/readiness and Azure OpenAI chat endpoints.
- `frontend/` — React + TypeScript voice UI.
- `tests/` — API readiness, Azure configuration, and chat endpoint checks.

## Local development

1. Copy `.env.example` to `.env`. Set `OPENAI_API_KEY` to your Azure OpenAI key (or set `AZURE_OPENAI_API_KEY` to the same value), and set the endpoint and deployment name. Never commit `.env`.
2. Install Python dependencies from `requirements.txt` (use Python 3.10+).
3. Start the backend with `uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`.
4. In another terminal, run `npm install` and `npm run dev` from `frontend/`, then open `http://127.0.0.1:5173`.
5. Grant microphone permission. The browser requires HTTPS outside `localhost`.

The Vite development server proxies API requests to FastAPI. To serve the UI from FastAPI, run `npm run build` in `frontend/`; FastAPI serves the generated `frontend/dist` directory when present.

## Tests and production build

- Install test dependencies with `pip install -r requirements-dev.txt`, then run `pytest`.
- Build and run the container with Docker Compose after creating `.env`.
- `GET /healthz` is a liveness probe; `GET /readyz` checks required API-key configuration.
- Terminate TLS at a trusted reverse proxy and use HTTPS/WSS for microphone access outside localhost.
- API keys stay on the backend. Transcript data is displayed in the browser and is not persisted by this application.

## Voice pipeline

Browser microphone → browser speech-recognition service → Azure OpenAI chat → browser speech synthesis. The same Azure key can be supplied through either `OPENAI_API_KEY` or `AZURE_OPENAI_API_KEY`. Browser speech recognition may use the browser vendor's speech service; recognized text is sent to the configured Azure deployment. This app does not store audio or chat history.