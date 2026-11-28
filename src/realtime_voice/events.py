"""Versioned control events shared by the browser and voice service."""

from __future__ import annotations

from typing import Any

from . import PROTOCOL_VERSION


def event(
    event_type: str,
    *,
    session_id: str,
    turn_id: int = 0,
    response_generation: int = 0,
    **payload: Any,
) -> dict[str, Any]:
    return {
        "protocol": PROTOCOL_VERSION,
        "type": event_type,
        "session_id": session_id,
        "turn_id": turn_id,
        "response_generation": response_generation,
        **payload,
    }
