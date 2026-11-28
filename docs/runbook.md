# Local voice-service runbook

The live service is intentionally independent from Ragam. Start it from this repository with its own `.venv`; do not use the old `legacy/live_voice.py` worker.

```sh
cd /Users/prateekgulati/perso/raga/realtime-voice
PYTHONPATH=src .venv/bin/python -m realtime_voice
curl http://127.0.0.1:7861/health
```

`ready: true` means the required settings are present. It does not verify a provider connection or the user's microphone/speaker path. Stop with Ctrl+C. A second ticket request while a session is active returns `409`; closing the WebSocket releases the slot.

The browser protocol is documented in [Ragam's canonical contract](../../ragam/docs/architecture/voice-protocol.md). The final acceptance procedure is [Ragam V1](../../ragam/docs/architecture/live-voice-v1.md): two consecutive turns, interruption and reconnect, then five headphone and five laptop-speaker turns over a vocal preview.
