"""Decision test: what would Ragam DO for each phrase?

Sends the live service's exact system prompt and tool to the configured LLM with a fixed player
state, validates the same tool arguments as browser.py, and compares the effect on the music with
what we expect. Run from the repo root:  PYTHONPATH=src .venv/Scripts/python scripts/eval_decisions.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from realtime_voice import rules  # noqa: E402
from realtime_voice.browser import PROMPT, music_tool_schemas  # noqa: E402
from realtime_voice.config import Settings, load_env  # noqa: E402

TOOLS = [{"type": "function", "function": schema.to_default_dict()} for schema in music_tool_schemas()]

CURRENT = {"id": "3599559", "title": "Landslide", "artist": "Fleetwood Mac"}
PREVIOUS = {"id": "1109731", "title": "Time", "artist": "Pink Floyd"}
PICKS = [{"id": "70322130", "title": "Holocene", "artist": "Bon Iver"},
         {"id": "142986206", "title": "Perfect", "artist": "Ed Sheeran"},
         {"id": "3135553", "title": "Teardrop", "artist": "Massive Attack"}]
PLAYER = {"track": CURRENT, "playback": "playing", "picks": PICKS, "previous_track": PREVIOUS,
          "track_at_speech_start": CURRENT, "moment": {"daypart": "late_night", "weekend": False}}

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
    ("Play Bohemian Rhapsody.", {"play:Bohemian Rhapsody"}),
    ("I need something calm.", {"next:themed"}),
    ("No dude, change.", {"next"}),
    ("Don't skip this one.", {"none"}),
    ("The drums sound terrible.", {"reflect"}),
    ("I think I need to end the session, can you end it?", {"end"}),
    ("I'm done for today, show me the recap.", {"end"}),
    ("This song feels like the end of the world.", {"reflect", "none"}),
    ("Give me something for right now.", {"suggest", "next:themed"}),
    ("I'm here with my friend Maya, she loves Khruangbin and I'm more into Radiohead. Find us something.", {"blend:2"}),
    ("We're listening together, I like Daft Punk and my brother likes Pink Floyd.", {"blend:2"}),
    ("I'm with my friend, find something for both of us.", {"none", "blend-ask"}),
    ("Play another song from Coldplay.", {"play-artist:coldplay"}),
    ("Give me another one by them.", {"play-artist:fleetwood mac"}),
    ("I need another song in the same vibe.", {"next", "next:themed", "suggest"}),
    ("My friend told me about this song.", {"none", "reflect"}),
    ("Play more Whitney Houston, I like her music.", {"play-artist:whitney houston"}),
    ("More Whitney Houston please.", {"play-artist:whitney houston"}),
    ("Could we hear something else from Whitney Houston?", {"play-artist:whitney houston"}),
    ("I'd love another one from them.", {"play-artist:fleetwood mac"}),
    ("Some more of their music would be great.", {"play-artist:fleetwood mac"}),
    ("The second one, please.", {"play:142986206"}),
    ("Don't play Whitney Houston. Keep this song on.", {"none"}),
]


def effect(call, words):
    if call is None:
        return "none"
    if call["name"] == "provider_error":
        return "provider_error"
    action = call["name"]
    args = json.loads(call["arguments"])
    validated = rules.validated_music_action(action, args)
    if validated is None:
        return "invalid_arguments"
    action, args = validated
    if action == "get_track_facts":
        return "facts"
    if action == "suggest_tracks":
        return "suggest"
    if action == "end_session":
        return "end"
    if action == "blend_tastes":
        people = [p for p in args.get("people") or [] if isinstance(p, dict) and p.get("artists")]
        return f"blend:{len(people)}" if len(people) >= 2 else "blend-ask"
    if action == "skip_track":
        return "next:themed" if args.get("themes") else "next"
    if action == "play_track":
        title = args.get("title")
        offered = next((pick["id"] for pick in PICKS if pick["title"] == title), None)
        if not title and not args.get("pick_id") and args.get("artist"):
            return f"play-artist:{args['artist'].lower()}"
        return f"play:{args.get('pick_id') or offered or title or CURRENT['id']}"
    if action == "record_preference":
        if args.get("preferred") in ("current", "previous"):
            return "compare"
        titles = [t["title"] for t in [CURRENT, PREVIOUS, *PICKS]]
        sentiment = rules.checked_sentiment(args.get("sentiment"), words, titles)
        # Match execute_music_tool: an unsupported inferred preference produces no
        # reflection or feedback, even if the model attempted record_preference.
        if not args.get("theme") and sentiment not in ("like", "dislike", "mixed"):
            return "none"
        if sentiment == "dislike":
            pick = args.get("pick_id")
            if pick and pick != CURRENT["id"]:
                return f"dislike-pick:{pick}"
            return "dislike-keep" if args.get("keep_playing") else "dislike-skip"
        return "like" if sentiment == "like" else "reflect"
    return f"unknown:{action}"


def ask(client, settings, phrase, *, player=PLAYER, history=()):
    extra = {"reasoning_effort": "low"} if "gpt-oss" in settings.llm_model else {}
    body = {"model": settings.llm_model, "temperature": 0.2, "max_completion_tokens": 512, "tools": TOOLS, **extra,
            "messages": [{"role": "system", "content": PROMPT + "\nPlayer state: " + json.dumps(player)},
                         *history,
                         {"role": "user", "content": phrase}]}
    url = settings.llm_base_url if settings.llm_base_url.endswith("/chat/completions") else settings.llm_base_url.rstrip("/") + "/chat/completions"
    for _ in range(6):
        r = client.post(url, json=body, headers={"Authorization": "Bearer " + settings.llm_api_key}, timeout=40)
        if r.status_code == 429:
            time.sleep(float(r.headers.get("retry-after", "8")) + 1)
            continue
        if r.status_code == 400:
            return {"name": "provider_error", "arguments": "{}"}, r.text[:200]
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        return calls[0]["function"] if calls else None, (msg.get("content") or "")[:90]
    raise RuntimeError("rate limited")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--contains', default='', help='Only evaluate phrases containing this text.')
    parser.add_argument('--runs', type=int, default=1, help='Repeat each selected case to check consistency.')
    options = parser.parse_args()
    cases = [case for case in CASES if options.contains.casefold() in case[0].casefold()] * max(1, options.runs)
    if not cases:
        parser.error('No matching cases')
    load_env(Path.cwd() / ".env")
    settings = Settings.from_env()
    fails = 0
    with httpx.Client() as client:
        for phrase, accepted in cases:
            call, said = ask(client, settings, phrase)
            got = effect(call, phrase)
            ok = got in accepted
            fails += not ok
            print(f"{'PASS' if ok else 'FAIL'}  {phrase:<42} -> {got:<24} expected {sorted(accepted)}"
                  + ("" if ok else f"\n      tool={call} said={said!r}"))
            time.sleep(2)
    print(f"\n{len(cases) - fails}/{len(cases)} passed")
    return int(bool(fails))


if __name__ == "__main__":
    raise SystemExit(main())
