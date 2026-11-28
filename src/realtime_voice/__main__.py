"""Run the local voice service."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from aioice import ice
import uvicorn
from loguru import logger

from .config import Settings, load_env
from .server import create_app


def allow_loopback_ice() -> None:
    # aioice omits loopback from host discovery. On the same Mac, a browser
    # with local-network access restricted can connect via 127.0.0.1.
    discover = ice.get_host_addresses

    def host_addresses(use_ipv4, use_ipv6):
        addresses = discover(use_ipv4, use_ipv6)
        if use_ipv4 and "127.0.0.1" not in addresses:
            addresses.insert(0, "127.0.0.1")
        return addresses

    ice.get_host_addresses = host_addresses


def main() -> None:
    load_env(Path.cwd() / ".env")
    settings = Settings.from_env()
    if not settings.ready:
        raise SystemExit(
            "Configure GRADIUM_API_KEY, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL and "
            "a 16+ character VOICE_SERVICE_TOKEN in realtime-voice/.env"
        )
    if settings.host in ("127.0.0.1", "localhost"):
        allow_loopback_ice()
    logger.disable("pipecat")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("aioice").setLevel(logging.WARNING)
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port, access_log=False)


if __name__ == "__main__":
    main()
