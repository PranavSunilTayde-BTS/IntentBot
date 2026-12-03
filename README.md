# Bajaj Markets Voice Assistant

A modular Pipecat voice assistant with a FastAPI WebRTC signaling service and a React browser interface. Each browser call gets an isolated Pipecat pipeline; the browser streams microphone audio and plays the assistant's spoken reply.

## Project layout

- `app/config.py` — environment configuration and startup validation.
- `app/prompts.py` — assistant behavior instructions.
- `app/bot.py` — one STT → LLM → TTS Pipecat pipeline per session.
- `app/main.py` — FastAPI health, ICE configuration, and WebRTC offer/ICE routes.
- `frontend/` — React + TypeScript voice UI.
- `tests/` — API readiness and WebRTC configuration checks.

## Local development

1. Copy `.env.example` to `.env` and set valid Smallest AI and OpenAI keys. Never commit `.env`.
2. Install Python dependencies from `requirements.txt` (use Python 3.10+).
3. Start the backend with `uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`.
4. In another terminal, run `npm install` and `npm run dev` from `frontend/`, then open `http://127.0.0.1:5173`.
5. Grant microphone permission. The browser requires HTTPS outside `localhost`.

The Vite development server proxies API requests to the local FastAPI service. To serve the UI from FastAPI, run `npm run build` in `frontend/`; FastAPI serves the generated `frontend/dist` directory when present.

## Tests and production build

- Install test dependencies with `pip install -r requirements-dev.txt`, then run `pytest`.
- Build and run the container with Docker Compose after creating `.env`.
- `GET /healthz` is a liveness probe; `GET /readyz` checks required API-key configuration.
- Keep `ALLOWED_ORIGINS` restricted to trusted browser origins. Terminate TLS at a trusted reverse proxy and use HTTPS for microphone access.
- The included ICE configuration exposes only public STUN URLs. Production calls between restrictive networks generally need TURN. Do not publish long-lived TURN credentials through `/api/ice-config`; use short-lived credentials and protect session creation with authentication/rate limiting before exposing the service publicly.
- API keys stay on the backend. The browser only receives public ICE server URLs. Transcript data is displayed in the browser and is not persisted by this application.

## Voice pipeline

Browser microphone → OpenAI speech recognition → OpenAI response → Smallest AI speech synthesis → browser audio playback. The pinned published Pipecat release (0.0.108) does not include its Smallest STT module, so this build uses OpenAI STT with the existing OpenAI key. Disconnecting a call cancels its pipeline; application shutdown closes active WebRTC connections and session tasks.