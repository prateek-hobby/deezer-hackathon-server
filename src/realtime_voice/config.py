"""Small, explicit configuration surface for the voice service."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit


def load_env(path: Path) -> None:
    """Load simple KEY=VALUE lines without overriding process variables."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = (part.strip() for part in line.split("=", 1))
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def configured(value: str | None) -> str:
    value = (value or "").strip()
    return "" if not value or value.startswith("YOUR_") else value


def chat_completions_url(base: str | None) -> str:
    value = configured(base)
    if not value:
        return ""
    if not value.endswith("/chat/completions"):
        value = value.rstrip("/") + "/chat/completions"
    parts = urlsplit(value)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username
        or parts.password
        or parts.fragment
        or parts.port not in (None, 443)
    ):
        return ""
    return value


@dataclass(frozen=True)
class Settings:
    gradium_api_key: str
    gradium_voice_id: str
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    service_token: str
    allowed_origin: str = "http://localhost:3000"
    websocket_url: str = "ws://127.0.0.1:7861/ws"
    host: str = "127.0.0.1"
    port: int = 7861
    ticket_ttl_seconds: int = 30
    session_ttl_seconds: int = 900

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "Settings":
        env = os.environ if environ is None else environ
        raw_port = configured(env.get("VOICE_PORT")) or "7861"
        try:
            port = int(raw_port)
        except ValueError:
            port = 7861
        return cls(
            gradium_api_key=configured(env.get("GRADIUM_API_KEY")),
            gradium_voice_id=configured(env.get("GRADIUM_VOICE_ID")),
            llm_base_url=chat_completions_url(env.get("LLM_BASE_URL")),
            llm_api_key=configured(env.get("LLM_API_KEY")),
            llm_model=configured(env.get("LLM_MODEL")),
            service_token=configured(env.get("VOICE_SERVICE_TOKEN")),
            allowed_origin=configured(env.get("VOICE_ALLOWED_ORIGIN")) or "http://localhost:3000",
            websocket_url=configured(env.get("VOICE_WS_URL")) or "ws://127.0.0.1:7861/ws",
            host=configured(env.get("VOICE_HOST")) or "127.0.0.1",
            port=port if 1 <= port <= 65535 else 7861,
        )

    @property
    def ready(self) -> bool:
        return bool(
            self.gradium_api_key
            and self.llm_base_url
            and self.llm_api_key
            and re.fullmatch(r"\S{1,100}", self.llm_model or "")
            and len(self.service_token) >= 16
        )

    def status(self) -> dict[str, bool | str | int]:
        return {
            "ready": self.ready,
            "configured": {
                "gradium": bool(self.gradium_api_key),
                "llm": bool(self.llm_base_url and self.llm_api_key and self.llm_model),
                "service_token": len(self.service_token) >= 16,
            },
            "protocol": "ragam.voice.v1",
            "port": self.port,
        }
