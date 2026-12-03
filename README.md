# Bajaj Markets Voice Assistant

A modular Pipecat voice assistant with a FastAPI WebSocket audio service and a React browser interface. Each browser call gets an isolated Pipecat pipeline; microphone and assistant audio travel over one WebSocket connection, so there is no WebRTC ICE/UDP/TURN negotiation.

## Project layout

- `app/config.py` — environment configuration and startup validation.
- `app/prompts.py` — assistant behavior instructions.
- `app/bot.py` — one STT → LLM → TTS Pipecat pipeline per session.
- `app/main.py` — FastAPI health/readiness endpoints and the voice WebSocket route.
- `frontend/` — React + TypeScript voice UI.
- `tests/` — API readiness and WebRTC configuration checks.

## Local development

1. Copy `.env.example` to `.env` and set a valid OpenAI API key. Never commit `.env`.
2. Install Python dependencies from `requirements.txt` (use Python 3.10+).
3. Start the backend with `uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`.
4. In another terminal, run `npm install` and `npm run dev` from `frontend/`, then open `http://127.0.0.1:5173`.
5. Grant microphone permission. The browser requires HTTPS outside `localhost`.

The Vite development server proxies API requests and upgrades `/ws/voice` to the local FastAPI service. To serve the UI from FastAPI, run `npm run build` in `frontend/`; FastAPI serves the generated `frontend/dist` directory when present.

## Tests and production build

- Install test dependencies with `pip install -r requirements-dev.txt`, then run `pytest`.
- Build and run the container with Docker Compose after creating `.env`.
- `GET /healthz` is a liveness probe; `GET /readyz` checks required API-key configuration.
- Terminate TLS at a trusted reverse proxy and use HTTPS/WSS for microphone access outside localhost.
- API keys stay on the backend. Transcript data is displayed in the browser and is not persisted by this application.

## Voice pipeline

Browser microphone → OpenAI speech recognition → OpenAI response → OpenAI speech synthesis → browser audio playback. All three AI stages use the same server-side OpenAI key; this removes the Smallest TTS endpoint that was returning HTTP 403. Disconnecting a call cancels its pipeline.