"""Read the Deezer catalogue through Ragam's existing Flask API."""
from __future__ import annotations

import asyncio
import unicodedata

import httpx


def catalogue_client():
    return httpx.AsyncClient(
        base_url="http://127.0.0.1:3000", headers={"Host": "localhost:3000"},
        timeout=5.0, trust_env=False,
    )


def clean_text(value):
    return " ".join(value.split())[:120] if isinstance(value, str) else ""


def normalized(value):
    return "".join(
        c for c in unicodedata.normalize("NFKD", value.casefold()) if c.isalnum()
    )


async def catalogue_matches(client, title, artist, *, exact_title=False):
    title, artist = clean_text(title), clean_text(artist)
    if not title and not artist:
        return {"ok": False, "error": "missing_catalogue_query"}
    try:
        async with asyncio.timeout(5):
            response = await client.get("/catalog/search", params={"q": " ".join(filter(None, (title, artist)))})
            response.raise_for_status()
            tracks = response.json()["tracks"]
        if not isinstance(tracks, list):
            raise ValueError("invalid catalogue tracks")
    except (TimeoutError, httpx.HTTPError, ValueError, TypeError, KeyError):
        return {"ok": False, "error": "catalogue_unavailable"}

    artist_key, title_key = normalized(artist), normalized(title)
    hits = []
    for track in tracks:
        if not isinstance(track, dict) or not all(isinstance(track.get(k), str) for k in ("title", "artist", "id")):
            continue
        if not track["id"].isdigit() or not track["title"].strip():
            continue
        if artist and normalized(track["artist"]) != artist_key:
            continue
        if exact_title and title and normalized(track["title"]) != title_key:
            continue
        hits.append(track)
    return {"ok": True, "tracks": hits} if hits else {"ok": False, "error": "no_catalogue_match"}


async def search_catalogue(client, title, artist):
    result = await catalogue_matches(client, title, artist)
    if not result["ok"]:
        return result
    return {"ok": True, "tracks": [
        {key: track[key] for key in ("id", "title", "artist")} | {"preview_available": bool(track.get("preview"))}
        for track in result["tracks"][:3]
    ]}


async def playable_match(client, title, artist, avoid=()):
    """The playable track for a named song, or for an artist alone ("another song by The Weeknd").
    avoid: tracks just heard ({"id", "title"}). With no title, the artist's other songs come first, so
    "another one" never replays the song playing (or a remaster of it). A named title always plays."""
    result = await catalogue_matches(client, title, artist, exact_title=True)
    if not result["ok"]:
        return result
    playable = [track for track in result["tracks"] if track.get("preview")]
    if not playable:
        return {"ok": False, "error": "catalogue_preview_unavailable"}
    if not clean_text(title) and avoid:
        heard_ids = {str(t.get("id")) for t in avoid if isinstance(t, dict)}
        heard_titles = {normalized(base_title(t.get("title", ""))) for t in avoid if isinstance(t, dict)}
        fresh = [t for t in playable if t["id"] not in heard_ids and normalized(base_title(t["title"])) not in heard_titles]
        if fresh:
            return {"ok": True, "track": fresh[0]}
        return {"ok": False, "error": "no_other_track"}
    return {"ok": True, "track": playable[0]}


def base_title(title):
    """'Blinding Lights (Remastered 2020) - Live' -> 'Blinding Lights': versions of one song."""
    title = title if isinstance(title, str) else ""
    for mark in (" (", " [", " - "):
        if mark in title:
            title = title.split(mark, 1)[0]
    return title


async def catalogue_facts(client, track_id, artist):
    if not track_id.isdigit():
        return {"ok": False, "error": "no_catalogue_match"}
    try:
        async with asyncio.timeout(5):
            response = await client.get(f"/catalog/track/{track_id}", params={"artist": "1"} if artist else None)
            response.raise_for_status()
            facts = response.json()
        if not isinstance(facts, dict):
            raise ValueError("invalid catalogue facts")
    except (TimeoutError, httpx.HTTPError, ValueError):
        return {"ok": False, "error": "catalogue_unavailable"}
    return {"ok": True, "facts": facts} if facts else {"ok": False, "error": "no_catalogue_match"}
