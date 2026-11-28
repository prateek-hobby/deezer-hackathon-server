"""Run the local voice service."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import uvicorn

from .config import Settings, load_env
from .server import create_app


def main() -> None:
    load_env(Path.cwd() / ".env")
    settings = Settings.from_env()
    if not settings.ready:
        raise SystemExit(
            "Configure GRADIUM_API_KEY, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL and "
            "a 16+ character VOICE_SERVICE_TOKEN in realtime-voice/.env"
        )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, access_log=False)


if __name__ == "__main__":
    main()
