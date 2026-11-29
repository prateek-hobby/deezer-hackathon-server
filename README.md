# Ragam realtime voice

This is the standalone Pipecat backend for the Ragam Deezer hackathon project. It handles live voice, Gradium transcription and speech, conversation context, and native tools that connect voice to Ragam’s player. The separate Ragam Flask app owns the catalogue, recommendations, and listener profile.

## Local setup

Use Python 3.12 (tested; Pipecat requires Python 3.11 or later).

```sh
# From the root of this repository
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Set the provider keys and the same random `VOICE_SERVICE_TOKEN` in this file and in Ragam's `.env`. The token must be at least 16 characters; use `openssl rand -hex 32` to generate it. Flask uses it to authenticate internal WebRTC signaling and legacy ticket requests. It is separate from every provider credential and must not be committed. Run the service independently:

```sh
PYTHONPATH=src .venv/bin/python -m realtime_voice
```

By default, the service listens on `127.0.0.1:7861`; the Ragam browser app runs separately on `http://localhost:3000/ragam/`. `GET /health` reports configuration/process readiness; it does not claim that provider connectivity or audible conversation has passed.

The current `/ragam/` page uses Pipecat SmallWebRTC and native RTVI. Its authenticated Flask endpoint proxies only WebRTC signaling to this service. The browser sends typed track and playback updates over RTVI to Ragam's Pipecat UIWorker. The standalone service handles the conversation and never imports Ragam's Flask application.

The older Companion proof of concept uses `ragam.voice.v1`: text WebSocket messages are versioned JSON control/events; input binary messages are PCM16 mono at 16 kHz, and output binary messages contain a 12-byte `RAGM` generation/sequence header followed by 48 kHz PCM16 mono. See the [local runbook](docs/runbook.md) for setup and browser checks.

## Checks

```sh
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests -v
```

The tests cover ticket expiry and single use, signaling authentication, payload validation, audio framing, and the optional voice energy estimate. Use the [local runbook](docs/runbook.md) for checks with real providers and audio devices.
