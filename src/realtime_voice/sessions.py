"""Single-use browser tickets and bounded live-session lifetime."""

from __future__ import annotations

import secrets
import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class VoiceSession:
    session_id: str
    track: dict[str, str]
    language: str
    speak: bool
    created_at: float
    owner_id: str = ''


@dataclass
class _Ticket:
    ticket: str
    session: VoiceSession
    expires_at: float
    redeemed: bool = False


class TicketStore:
    """At most one active browser session in V1; expired tickets never consume it."""

    def __init__(self, *, ticket_ttl: int = 30, session_ttl: int = 900, clock=time.monotonic):
        self.ticket_ttl = ticket_ttl
        self.session_ttl = session_ttl
        self._clock = clock
        self._lock = threading.RLock()
        self._tickets: dict[str, _Ticket] = {}
        self._active: dict[str, VoiceSession] = {}

    def _clean(self) -> None:
        now = self._clock()
        for token, ticket in list(self._tickets.items()):
            if ticket.expires_at <= now:
                self._tickets.pop(token, None)
        for sid, session in list(self._active.items()):
            if session.created_at + self.session_ttl <= now:
                self._active.pop(sid, None)

    def replace_owner(self, owner_id: str) -> list[str]:
        """Drop stale tickets/sessions belonging to one browser session only."""
        if not owner_id:
            return []
        with self._lock:
            self._clean()
            released = []
            for token, ticket in list(self._tickets.items()):
                if ticket.session.owner_id == owner_id:
                    self._tickets.pop(token, None)
            for session_id, session in list(self._active.items()):
                if session.owner_id == owner_id:
                    self._active.pop(session_id, None)
                    released.append(session_id)
            return released

    def issue(self, track: dict[str, str], language: str, speak: bool,
              owner_id: str = '') -> tuple[str, VoiceSession, float]:
        with self._lock:
            self._clean()
            if self._active or self._tickets:
                raise RuntimeError("busy")
            session = VoiceSession(
                session_id=secrets.token_urlsafe(18),
                track=dict(track),
                language=language,
                speak=speak,
                created_at=self._clock(),
                owner_id=owner_id,
            )
            token = secrets.token_urlsafe(32)
            expires = self._clock() + self.ticket_ttl
            self._tickets[token] = _Ticket(token, session, expires)
            return token, session, expires

    def redeem(self, token: str) -> VoiceSession | None:
        with self._lock:
            self._clean()
            ticket = self._tickets.get(token)
            if not ticket or ticket.redeemed:
                return None
            ticket.redeemed = True
            self._tickets.pop(token, None)
            self._active[ticket.session.session_id] = ticket.session
            return ticket.session

    def release(self, session_id: str) -> None:
        with self._lock:
            self._active.pop(session_id, None)

    def active(self) -> int:
        with self._lock:
            self._clean()
            return len(self._active)

    def pending(self) -> int:
        with self._lock:
            self._clean()
            return len(self._tickets)
