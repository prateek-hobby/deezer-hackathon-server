# Ragam realtime voice

This is the standalone Pipecat service for Ragam V1. It owns live turn detection, Gradium STT/TTS, the bounded conversation context, the configured LLM, and timing logs. It does not import Ragam's Flask application, catalogue, recommendations, or listener profile.

## Local setup

```sh
cd /Users/prateekgulati/perso/raga/realtime-voice
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Set the provider keys and the same random `VOICE_SERVICE_TOKEN` in this file and in Ragam's `.env`. The token must be at least 16 characters; use `openssl rand -hex 32` to generate it. It authenticates Flask's internal ticket/session requests to Pipecat, so a browser or another local process cannot mint voice tickets or release sessions. It is separate from every provider credential and must not be committed. Run the service independently:

```sh
PYTHONPATH=src .venv/bin/python -m realtime_voice
```

It binds only to `127.0.0.1:7861`. `GET /health` reports configuration/process readiness; it does not claim that provider connectivity or audible conversation has passed.

The browser protocol is `ragam.voice.v1`: text WebSocket messages are versioned JSON control/events; input binary messages are PCM16 mono at 16 kHz, and output binary messages contain a 12-byte `RAGM` generation/sequence header followed by 48 kHz PCM16 mono. The canonical contract is [voice-protocol.md](../ragam/docs/architecture/voice-protocol.md), and the acceptance gates live in [Ragam's architecture plan](../ragam/docs/architecture/live-voice-v1.md) when the two repositories are siblings.

## Checks

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The tests cover ticket expiry/single use, authentication, payload validation and the audio/control serializer. A real run still needs the Companion acceptance script: five headphone turns and five laptop-speaker turns with a vocal preview, including interruption and reconnect.
