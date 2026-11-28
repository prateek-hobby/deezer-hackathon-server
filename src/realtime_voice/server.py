"""FastAPI surface for authenticated tickets and a local browser WebSocket."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket

from . import PROTOCOL_VERSION
from .browser import BrowserVoice
from .config import Settings
from .pipeline import run_pipeline
from .sessions import TicketStore

LOG = logging.getLogger("ragam.realtime_voice")


def _valid_track(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"id", "title", "artist"}
        and isinstance(value["id"], str)
        and 1 <= len(value["id"]) <= 64
        and isinstance(value["title"], str)
        and 1 <= len(value["title"].strip()) <= 200
        and isinstance(value["artist"], str)
        and len(value["artist"]) <= 200
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    tickets = TicketStore(ticket_ttl=settings.ticket_ttl_seconds, session_ttl=settings.session_ttl_seconds)
    running_tasks: dict[str, asyncio.Task] = {}
    issue_lock = asyncio.Lock()
    browser_voice = BrowserVoice(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await browser_voice.close()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    browser_voice.register(app)

    @app.get("/health")
    async def health():
        return {**settings.status(), "active_sessions": tickets.active() + len(browser_voice.peers),
                "pending_tickets": tickets.pending()}

    @app.post("/internal/sessions")
    async def issue_session(request: Request):
        auth = request.headers.get("Authorization", "")
        expected = "Bearer " + settings.service_token
        if not settings.service_token or not hmac.compare_digest(auth, expected):
            raise HTTPException(status_code=403, detail="forbidden")
        raw = await request.body()
        if len(raw) > 16_384:
            raise HTTPException(status_code=413, detail="body_too_large")
        try:
            body = json.loads(raw)
        except (TypeError, ValueError):
            raise HTTPException(status_code=400, detail="invalid_request") from None
        if (
            not isinstance(body, dict)
            or set(body) != {"track", "lang", "speak"}
            or not _valid_track(body["track"])
            or body["lang"] not in {"en", "fr", "any"}
            or not isinstance(body["speak"], bool)
        ):
            raise HTTPException(status_code=400, detail="invalid_request")
        owner_id = request.headers.get("X-Ragam-Session", "")
        if len(owner_id) > 128:
            raise HTTPException(status_code=400, detail="invalid_request")
        async with issue_lock:
            for old_session_id in tickets.replace_owner(owner_id):
                old_task = running_tasks.get(old_session_id)
                if old_task and old_task is not asyncio.current_task():
                    old_task.cancel()
            try:
                ticket, session, expires = tickets.issue(
                    {key: value.strip() for key, value in body["track"].items()},
                    body["lang"], body["speak"], owner_id,
                )
            except RuntimeError:
                LOG.info("voice session busy active=%d pending=%d owner_present=%s",
                         tickets.active(), tickets.pending(), bool(owner_id))
                raise HTTPException(status_code=409, detail="busy") from None
        return {
            "protocol": PROTOCOL_VERSION,
            "session_id": session.session_id,
            "ticket": ticket,
            "expires_at": expires,
            "websocket_url": settings.websocket_url,
            "audio": {"input": {"format": "pcm_s16le", "sample_rate": 16000, "channels": 1},
                       "output": {"format": "pcm_s16le", "sample_rate": 48000, "channels": 1}},
        }

    @app.delete("/internal/sessions/{session_id}")
    async def release_session(session_id: str, request: Request):
        auth = request.headers.get("Authorization", "")
        expected = "Bearer " + settings.service_token
        if not settings.service_token or not hmac.compare_digest(auth, expected):
            raise HTTPException(status_code=403, detail="forbidden")
        task = running_tasks.get(session_id)
        if task and task is not asyncio.current_task():
            task.cancel()
        tickets.release(session_id)
        return {"released": bool(task)}

    @app.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        origin = websocket.headers.get("origin", "")
        if origin != settings.allowed_origin:
            await websocket.close(code=4403)
            return
        await websocket.accept(subprotocol=PROTOCOL_VERSION)
        try:
            raw = await asyncio.wait_for(websocket.receive_text(), timeout=5)
            hello = json.loads(raw)
            token = hello.get("ticket") if isinstance(hello, dict) else None
        except (asyncio.TimeoutError, ValueError, TypeError):
            await websocket.close(code=4400)
            return
        if not isinstance(token, str):
            await websocket.close(code=4401)
            return
        session = tickets.redeem(token)
        if session is None:
            await websocket.close(code=4401)
            return
        await websocket.send_text(json.dumps({
            "protocol": PROTOCOL_VERSION,
            "type": "ready",
            "session_id": session.session_id,
            "turn_id": 0,
            "response_generation": 0,
            "audio": {"input_sample_rate": 16000, "output_sample_rate": 48000, "channels": 1},
        }, separators=(",", ":")))
        running_tasks[session.session_id] = asyncio.current_task()
        try:
            await run_pipeline(websocket, session, settings)
        finally:
            running_tasks.pop(session.session_id, None)
            tickets.release(session.session_id)

    return app
