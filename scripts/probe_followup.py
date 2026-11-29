"""How often is the spoken follow-up after a tool call empty? (Empty = Ragam says nothing.)

Replays the second LLM call of a voice turn: REPLY_PROMPT, the listener's words, the tool call
and its result, with no tools offered (as browser.py does). Run from the repo root:
  PYTHONPATH=src .venv/Scripts/python scripts/probe_followup.py [runs]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from realtime_voice.browser import REPLY_PROMPT  # noqa: E402
from realtime_voice.config import Settings, load_env  # noqa: E402

CASES = [
    ("Play more Whitney Houston, I like her music.", "skip_track", {},
     {"ok": False, "error": "no_playable_recommendation"}),
    ("Give me more songs.", "suggest_tracks", {"themes": []}, {"ok": True, "tracks": [
        {"id": "1", "title": "U Can't Touch This", "artist": "MC Hammer"},
        {"id": "2", "title": "I Hate The Way I Look Today.", "artist": "Raye"},
        {"id": "3", "title": "Treat People With Kindness", "artist": "Harry Styles"},
    ]}),
    ("I love this song.", "record_preference", {"sentiment": "like"}, {"ok": True, "reflected": True, "music_changed": False}),
    ("Play Adventure of a Lifetime by Coldplay.", "play_track", {"title": "Adventure of a Lifetime", "artist": "Coldplay"},
     {"ok": True, "track": {"id": "111482314", "title": "Adventure of a Lifetime", "artist": "Coldplay"}, "music_changed": True}),
]


def main(runs=5):
    load_env(Path.cwd() / ".env")
    s = Settings.from_env()
    url = s.llm_base_url if s.llm_base_url.endswith("/chat/completions") else s.llm_base_url.rstrip("/") + "/chat/completions"
    extra = {"reasoning_effort": "low"} if "gpt-oss" in s.llm_model else {}
    with httpx.Client() as client:
        for words, tool, args, result in CASES:
            empty = 0
            for i in range(runs):
                messages = [
                    {"role": "system", "content": REPLY_PROMPT},
                    {"role": "user", "content": words},
                    {"role": "assistant", "content": None, "tool_calls": [
                        {"id": f"call_{i}", "type": "function", "function": {"name": tool, "arguments": json.dumps(args)}}]},
                    {"role": "tool", "tool_call_id": f"call_{i}", "content": json.dumps(result)},
                ]
                body = {"model": s.llm_model, "temperature": 0.2, "max_completion_tokens": 512, "messages": messages, **extra}
                for _ in range(6):
                    r = client.post(url, json=body, headers={"Authorization": "Bearer " + s.llm_api_key}, timeout=40)
                    if r.status_code != 429:
                        break
                    time.sleep(float(r.headers.get("retry-after", "8")) + 1)
                if r.status_code != 200:
                    print(f"  HTTP {r.status_code}: {r.text[:160]}")
                    empty += 1
                    continue
                choice = r.json()["choices"][0]
                content = (choice["message"].get("content") or "").strip()
                if not content:
                    empty += 1
                print(f"  {'EMPTY' if not content else 'ok   '} finish={choice.get('finish_reason')} "
                      f"tool_calls={bool(choice['message'].get('tool_calls'))} said={content[:70]!r}")
                time.sleep(1.5)
            print(f"{tool}: {empty}/{runs} follow-ups were empty or failed\n")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
