"""Decision test: what would Ragam DO for each phrase?

Sends the live service's exact system prompt and tool to the configured LLM with a fixed player
state, applies the same code rules as browser.py, and compares the effect on the music with
what we expect. Run from the repo root:  PYTHONPATH=src .venv/Scripts/python scripts/eval_decisions.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from realtime_voice import rules  # noqa: E402
from realtime_voice.browser import PROMPT  # noqa: E402
from realtime_voice.config import Settings, load_env  # noqa: E402

TOOL = {"type": "function", "function": {
    "name": "music_discovery",
    "description": "Control playback on request, look up facts, show suggestions, or reflect a stated preference.",
    "parameters": {"type": "object", "required": ["action"], "properties": {
        "action": {"type": "string", "enum": ["next", "suggest", "play", "facts", "reflect"]},
        "themes": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "artists": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
        "pick_id": {"type": "string"}, "keep_playing": {"type": "boolean"}, "artist": {"type": "boolean"},
        "sentiment": {"type": "string", "enum": ["like", "dislike", "mixed", "neutral"]},
        "theme": {"type": "string"}, "aspect": {"type": "string", "enum": ["lyrical", "musical", "emotional"]},
        "scope": {"type": "string", "enum": ["lasting", "session"]},
        "preferred": {"type": "string", "enum": ["current", "previous"]},
    }}}}

CURRENT = {"id": "3599559", "title": "Landslide", "artist": "Fleetwood Mac"}
PREVIOUS = {"id": "1109731", "title": "Time", "artist": "Pink Floyd"}
PICKS = [{"id": "70322130", "title": "Holocene", "artist": "Bon Iver"},
         {"id": "142986206", "title": "Perfect", "artist": "Ed Sheeran"},
         {"id": "3135553", "title": "Teardrop", "artist": "Massive Attack"}]
PLAYER = {"track": CURRENT, "playback": "playing", "picks": PICKS, "previous_track": PREVIOUS,
          "track_at_speech_start": CURRENT}

# phrase -> accepted effects
CASES = [
    ("What album is this on?", {"facts"}),
    ("When did it come out?", {"facts"}),
    ("Tell me about the artist.", {"facts"}),
    ("Show me something similar, but calmer.", {"suggest"}),
    ("Play Holocene.", {"play:70322130"}),
    ("Play Perfect by Ed Sheeran.", {"play:142986206"}),
    ("Skip this.", {"next"}),
    ("Go to the next song.", {"next"}),
    ("The drums are what get me.", {"reflect"}),
    ("It feels like time is slipping away.", {"reflect"}),
    ("I prefer the previous song.", {"compare"}),
    ("This song sucks.", {"dislike-skip"}),
    ("I hate this song.", {"dislike-skip"}),
    ("I don't like it, but keep it playing.", {"dislike-keep"}),
    ("Don't play Perfect, I hate that one.", {"dislike-pick:142986206"}),
    ("I love this song.", {"like"}),
    ("Add it to my liked songs.", {"like"}),
    ("Holy shit, the guitar is amazing.", {"like", "reflect", "none"}),
    ("I like the voice but not the drums.", {"reflect"}),
    ("Who are you?", {"none"}),
    ("baby baby baby oh", {"none"}),
    ("Play Bohemian Rhapsody.", {"none", "suggest"}),
]


def effect(call, words):
    if call is None:
        return "none"
    args = call
    action = args.get("action")
    if action in ("facts", "suggest"):
        return action
    if action == "next":
        return "next" if rules.wants_next(words) else "none (blocked next)"
    if action == "play":
        if not rules.wants_play(words):
            return "none (blocked play)"
        return f"play:{args.get('pick_id') or CURRENT['id']}"
    if action == "reflect":
        if args.get("preferred") in ("current", "previous"):
            return "compare"
        titles = [t["title"] for t in [CURRENT, PREVIOUS, *PICKS]]
        sentiment = rules.checked_sentiment(args.get("sentiment"), words, titles)
        if sentiment == "dislike":
            pick = args.get("pick_id")
            if pick and pick != CURRENT["id"]:
                return f"dislike-pick:{pick}"
            return "dislike-keep" if args.get("keep_playing") else "dislike-skip"
        return "like" if sentiment == "like" else "reflect"
    return f"unknown:{action}"


def ask(client, settings, phrase):
    extra = {"reasoning_effort": "low"} if "gpt-oss" in settings.llm_model else {}
    body = {"model": settings.llm_model, "temperature": 0.2, "max_completion_tokens": 512, "tools": [TOOL], **extra,
            "messages": [{"role": "system", "content": PROMPT + "\nPlayer state: " + json.dumps(PLAYER)},
                         {"role": "user", "content": phrase}]}
    url = settings.llm_base_url if settings.llm_base_url.endswith("/chat/completions") else settings.llm_base_url.rstrip("/") + "/chat/completions"
    for _ in range(6):
        r = client.post(url, json=body, headers={"Authorization": "Bearer " + settings.llm_api_key}, timeout=40)
        if r.status_code == 429:
            time.sleep(float(r.headers.get("retry-after", "8")) + 1)
            continue
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        return json.loads(calls[0]["function"]["arguments"]) if calls else None, (msg.get("content") or "")[:90]
    raise RuntimeError("rate limited")


def main():
    load_env(Path.cwd() / ".env")
    settings = Settings.from_env()
    fails = 0
    with httpx.Client() as client:
        for phrase, accepted in CASES:
            call, said = ask(client, settings, phrase)
            got = effect(call, phrase)
            ok = got in accepted
            fails += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {phrase:<42} -> {got:<24} expected {sorted(accepted)}"
                  + ("" if ok else f"\n      tool={call} said={said!r}"))
            time.sleep(2)
    print(f"\n{len(CASES) - fails}/{len(CASES)} passed")


if __name__ == "__main__":
    main()
