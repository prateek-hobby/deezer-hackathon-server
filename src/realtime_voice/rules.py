"""Validate tool arguments and explicit preference evidence; filter stray transcripts.

The LLM owns conversational intent and tool selection. Runtime validation checks data
shapes, not whether the listener used a particular command phrase.
"""
from __future__ import annotations

import re

from pipecat.frames.frames import Frame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


def _words(text: str) -> list[str]:
    return re.findall(r"[\w'’]+", text.lower())


def _has(pattern: re.Pattern, text: str) -> bool:
    return bool(pattern.search(text.lower()))


# Clear dislike of a song. "bad" alone is left out on purpose ("not bad").
DISLIKE_CUE = re.compile(
    r"\b(hate|hated|sucks?|don'?t (really )?like|do not like|didn'?t like|dislike|not for me|not my (thing|style|vibe)|"
    r"boring|awful|terrible|horrible|annoying|crap|shit|trash|garbage|worst|can'?t stand|cringe|"
    r"déteste|nul|nulle|j'?aime pas|n'?aime pas|pas pour moi|chiant|horrible|insupportable)\b")
# Clear liking of a song. "like" counts only as a verb ("I like it", "really like"), not "feels like".
LIKE_CUE = re.compile(
    r"\b((i|we|really|totally|so|do|definitely|actually|kinda|i'?d)\s+(really\s+|totally\s+|so\s+|kinda\s+)?"
    r"(like|liked|love|loved|enjoy|enjoyed|dig)|like (it|this|that|this one|the song|the track)|"
    r"love|loving|adore|great|amazing|awesome|beautiful|gorgeous|fantastic|incredible|perfect|favou?rite|"
    r"banger|so good|really good|is good|'?s good|so nice|is nice|j'?adore|j'?aime|génial|magnifique|superbe|"
    r"trop bien|canon|(add|save|put) (it |this |this song |this one )?(to|in|into) (my )?(liked|loved|likes|favou?rites)|"
    r"heart (it|this)|ajoute(-la|-le)? (à|aux) (mes )?(favoris|titres? (aimés|coups de cœur)))\b")
NEGATED_LIKE = re.compile(r"\b(don'?t|do not|didn'?t|never)\s+(really\s+)?(like|love|enjoy)\b|n'?aime pas|j'?aime pas")
NOT_POSITIVE = re.compile(r"\bnot (that |so |very |really |too )?(great|good|nice|amazing|awesome|beautiful|perfect)\b")
SONG_ASPECT = re.compile(r"\b(chorus|verse|bridge|drums|vocals|guitar|lyrics|production|bass|beat)\b")
WHOLE_SONG = re.compile(r"\b(this|that|the|whole|entire)\s+(song|track|one)\b")

# One-word turns that are real commands; any other single word is treated as noise
# (a cough, a lyric leaking from the speakers, "um").
SHORT_COMMANDS = {
    "next", "skip", "stop", "pause", "play", "again", "replay", "yes", "no", "yeah", "nope", "sure",
    "thanks", "hello", "hi", "hey", "louder", "suivant", "suivante", "stop", "oui", "non", "merci", "encore",
    "salut", "bonjour",
}


MUSIC_ACTIONS = frozenset({
    "search_catalogue", "get_track_facts", "play_track", "skip_track",
    "suggest_tracks", "blend_tastes", "record_preference", "end_session",
})


def validated_music_action(name, args):
    """Accept model-selected tools with valid arguments; do not reinterpret language."""
    if name not in MUSIC_ACTIONS or not isinstance(args, dict):
        return None
    for key in ("title", "artist", "pick_id"):
        value = args.get(key)
        if value is not None and (not isinstance(value, str) or len(value) > 200):
            return None
    if args.get("similar") is not None and not isinstance(args["similar"], bool):
        return None
    themes = args.get("themes")
    if themes is not None and (not isinstance(themes, list) or len(themes) > 3
                               or any(not isinstance(theme, str) for theme in themes)):
        return None
    return name, args


def sentiment_from_words(words: str) -> str | None:
    """'dislike', 'like' or None when the listener's words don't clearly say either."""
    text = words.lower()
    dislike = bool(DISLIKE_CUE.search(text) or NEGATED_LIKE.search(text))
    like = bool(LIKE_CUE.search(NEGATED_LIKE.sub(" ", text))) and not NOT_POSITIVE.search(text)
    if dislike and like:
        return None  # mixed or enthusiastic swearing: never act on it
    return "dislike" if dislike else "like" if like else None


def without_titles(words: str, titles) -> str:
    """Song titles are names, not opinions: "Don't play Perfect" must not read as praise."""
    text = words
    for title in sorted((t for t in titles or [] if isinstance(t, str) and t.strip()), key=len, reverse=True):
        text = re.sub(re.escape(title.strip()), " ", text, flags=re.IGNORECASE)
    return text


def checked_sentiment(proposed: str | None, words: str, titles=()) -> str:
    """The listener's words decide like/dislike. The LLM's label is kept only when the words support it,
    and a clear "I hate this song" counts even if the LLM labelled it neutral. Mixed stays mixed."""
    listener_words = without_titles(words, titles)
    said = sentiment_from_words(listener_words)
    if said == "dislike" and SONG_ASPECT.search(listener_words.lower()) and not WHOLE_SONG.search(listener_words.lower()):
        return "mixed"
    if proposed in ("like", "dislike"):
        return proposed if said == proposed else "neutral"
    if proposed == "mixed":
        return "mixed"
    return said or "neutral"


def is_noise(text: str) -> bool:
    words = _words(text)
    return not words or (len(words) == 1 and words[0] not in SHORT_COMMANDS)


class NoiseGate(FrameProcessor):
    """Drops stray one-word transcripts before they can start a turn or reach the LLM."""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, (TranscriptionFrame, InterimTranscriptionFrame)) and is_noise(frame.text):
            return
        await self.push_frame(frame, direction)
