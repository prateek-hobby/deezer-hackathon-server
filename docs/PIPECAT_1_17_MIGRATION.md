# Pipecat 1.17.0 migration check

Date: 2026-11-29

This records the migration and automated regression checks for the `deezer copy` working example. The full manual flows remain in [Ragam's discovery acceptance checklist](../../ragam/docs/DISCOVERY_ACCEPTANCE.md).

## Migration

- Voice service baseline: `main` at `f7741c6` with Pipecat 1.5.0.
- Ragam app baseline: `main` at `7c6e3b6`.
- Pipecat is pinned to 1.17.0 in `pyproject.toml`, `requirements.txt`, and `uv.lock`.
- The original `deezer-hackathon/.venv` remains on 1.5.0 for rollback. Pipecat 1.17.0 is installed in `/private/tmp/deezer-hackathon-pipecat-1.17`.
- `browser.py` imports Pipecat's current function/tool schema modules and falls back to the 1.5-compatible module path. No LLM routing, turn strategy, provider setting, or music behavior was changed.
- The app `.env` and service `.env` were not edited or displayed. Both service health checks reported Gradium, LLM, and service token configured.
- No Jev integration was made. The Jev comparison is a later experiment; this migration does not require a TypeSafe key.

## Automated evidence

| Check | Pipecat 1.5.0 baseline | Pipecat 1.17.0 |
| --- | --- | --- |
| Voice service unit suite (`unittest discover -s tests`) | PASS, 26 tests | PASS, 26 tests |
| Flask app suite (`unittest discover -s tests`) | PASS, 91 tests | PASS, 91 tests |
| Browser voice bundle build | PASS | PASS |
| Playground tests | PASS, 4 tests | PASS, 4 tests |
| Chromium discovery tests | PASS, 13 tests | PASS, 13 tests |
| Service health on port 7861 | PASS, ready; all three required config flags true | PASS, ready; all three required config flags true |
| `/ragam/` on `http://localhost:3000/ragam/` | PASS, HTTP 200 | PASS, HTTP 200 |
| Current WebRTC signaling route tests | PASS, auth/owner validation | PASS, auth/owner validation |
| Legacy WebSocket and PCM framing tests | PASS, origin/ticket and serializer coverage | PASS, origin/ticket and serializer coverage |

The service tests cover WebRTC signaling authentication and ownership, WebSocket origin and single-use ticket behavior, and legacy PCM16 framing. A live browser offer and spoken turn were not exercised by these automated checks.

## Live discovery flows

`BLOCKED` means a signed-in listener must speak to the live service and observe Deezer playback before a result can be recorded. This matrix has no live pass/fail outcomes yet. Run each version with the same track conditions and phrases from `DISCOVERY_ACCEPTANCE.md`, recording playback and logs.

| Flow | Pipecat 1.5.0 | Pipecat 1.17.0 |
| --- | --- | --- |
| 1. Natural preview ending and replay | BLOCKED — manual live check | BLOCKED — manual live check |
| 2. Track and artist facts | BLOCKED — manual live check | BLOCKED — manual live check |
| 3. Reflection near preview end | BLOCKED — manual live check | BLOCKED — manual live check |
| 4. Suggestions and explicit playback | BLOCKED — manual live check | BLOCKED — manual live check |
| 5. Relative preference comparison | BLOCKED — manual live check | BLOCKED — manual live check |
| 6. No false learning or playback | BLOCKED — manual live check | BLOCKED — manual live check |
| 7. No-picks recovery, end and reconnect | BLOCKED — manual live check | BLOCKED — manual live check |
| 8. Reject current song | BLOCKED — manual live check | BLOCKED — manual live check |
| 9. Reject offered pick / keep current track | BLOCKED — manual live check | BLOCKED — manual live check |
| 10. Search while voice is active | BLOCKED — manual live check | BLOCKED — manual live check |
| 11. Named catalogue playback and follow-up facts | BLOCKED — manual live check | BLOCKED — manual live check |
| 12. Catalogue search without playback | BLOCKED — manual live check | BLOCKED — manual live check |
| 13. Follow-up after search and stalled voice recovery | BLOCKED — manual live check | BLOCKED — manual live check |
| 14. Mood change versus ranked suggestions | BLOCKED — manual live check | BLOCKED — manual live check |
| 15. Listening together / bridge picks | BLOCKED — manual live check | BLOCKED — manual live check |
| 16. End session, recap, and liked-track playlist | BLOCKED — manual live check | BLOCKED — manual live check |
| Headphones and speaker interruption/ducking | BLOCKED — manual live check | BLOCKED — manual live check |
| Speech-end-to-reply timing on matched phrases | BLOCKED — manual live check | BLOCKED — manual live check |

## Current local state

The selected Ragam app is running on port 3000 and the Pipecat 1.17.0 service is running on port 7861. Open `http://localhost:3000/ragam/`, sign in to Deezer, and hard-reload before the live checks. After the 1.17.0 flows are recorded, switch only the voice process to the preserved `.venv` for the 1.5.0 comparison.
