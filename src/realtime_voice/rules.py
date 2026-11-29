"""Deterministic rules on top of the LLM: what the listener must actually say before
Ragam changes the music or records a like/dislike, and a gate for stray transcripts.

The LLM proposes an action; these checks decide whether the listener's own words
support it. Anything unclear does nothing, so the music never changes by accident.
"""
from __future__ import annotations

import re

from pipecat.frames.frames import Frame, InterimTranscriptionFrame, TranscriptionFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


def _words(text: str) -> list[str]:
    return re.findall(r"[\w'’]+", text.lower())


def _has(pattern: re.Pattern, text: str) -> bool:
    return bool(pattern.search(text.lower()))


# Explicit requests to move on. "change" alone is too vague ("it changed my mood"), so it needs an object.
NEXT_CUE = re.compile(
    r"\b(next|skip|another (one|song|track)|something else|change (the |this )?(song|track|music)|"
    r"(just |no,? (dude,? )?)change( it)?|change it|switch (it|the song|tracks?)|move on|"
    r"(play|put on) (something|another)|i (need|want) something \w+|different (song|track)|"
    r"(give|play) me (something|a song|a track|another)|something for (right )?now|"
    r"suivant|suivante|passe|zappe|une autre|autre chose|change de (chanson|musique|morceau))\b")
# Explicit requests to start playback.
PLAY_CUE = re.compile(r"\b(play|put on|start|listen to|let'?s hear|replay|again|joue|mets|lance|écouter|rejoue)\b")
PLAYBACK_NEGATION = re.compile(
    r"\b(don['’]?t|do not|never|please don['’]?t|ne)\s+(skip|change|switch|play|put on|start|replay|joue|passe|change)\b"
)
OFFERED_CHOICE = re.compile(r"^(the\s+)?(first|second|third|last|premier|deuxième|troisième)(\s+one)?[.!]?$")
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


def wants_next(words: str) -> bool:
    return not _has(PLAYBACK_NEGATION, words) and _has(NEXT_CUE, words)


def wants_play(words: str) -> bool:
    return not _has(PLAYBACK_NEGATION, words) and _has(PLAY_CUE, words)


def allows_music_action(name, words, args):
    if name == "skip_track":
        return wants_next(words) or bool(args.get("themes")) and wants_play(words)
    if name == "play_track":
        return wants_play(words) or bool(args.get("pick_id") and OFFERED_CHOICE.fullmatch(words.strip().lower()))
    if name == "end_session":
        return wants_end(words)
    if name == "blend_tastes":
        return wants_blend(words)
    return True


# Browsing requests: see options without changing the song ("show me something calmer").
SUGGEST_CUE = re.compile(
    r"\b(show|suggest|suggestions?|recommend|recommendations?|options|similar|more like (this|that)|what else|"
    r"give me (some|a few)|any (other )?ideas|propose|propositions?|montre|suggère|recommande)\b")
# Comparisons between two songs ("I prefer the previous song", "this is better than the last one").
COMPARE_CUE = re.compile(r"\b(prefer|preferred|better than|worse than|more than the|je préfère|mieux que)\b")
PREVIOUS_REF = re.compile(r"\b(previous|last|other|before|earlier|first one|précédente?|d'avant|l'autre)\b")


# Ending the listening session ("can you end the session", "I'm done for today", "show me the recap").
END_CUE = re.compile(
    r"\b((end|finish|stop|close|wrap up|wrap)\b.{0,25}\b(session|conversation|for (today|now|tonight)|here)|"
    r"(i'?m|we'?re|i am|we are) (done|finished)( for (today|now|tonight))?|that'?s all( for (today|now))?|"
    r"show (me )?(the |my )?(recap|summary)|(the |my )?recap|terminer?|termine (la )?session|fin de (la )?session|"
    r"c'?est (tout|fini))\b")


# Listening with someone else ("I'm with my friend", "for both of us", "we both like").
BLEND_CUE = re.compile(
    r"\b(with (my|a|our) (friend|girlfriend|boyfriend|partner|wife|husband|mom|mum|mother|dad|father|brother|sister|"
    r"roommate|flatmate|colleague|family|kids?|son|daughter|date)|we('re| are)? (both|listening)|both of us|"
    r"for (both of )?us|for the two of us|together|(my|our) (friend|girlfriend|boyfriend|partner|wife|husband|sister|"
    r"brother|mom|dad|roommate) (likes?|loves?|is into|prefers?|listens to)|"
    r"(she|he|they) (likes?|loves?|is into|are into|prefers?)|avec (mon|ma|mes) (ami|amie|amis|copine|copain|pote)|"
    r"tous les deux|ensemble|pour nous)\b")


def wants_blend(words: str) -> bool:
    return _has(BLEND_CUE, words)


def wants_end(words: str) -> bool:
    return _has(END_CUE, words)


# "Same vibe / same genre": keep the playing song's genre instead of exploring.
SAME_VIBE_CUE = re.compile(
    r"\b((same|similar) (vibe|genre|style|mood|energy|kind|type|feel|sound)|more like (this|that)|like this (one|song|track)|"
    r"something similar|in the same (vein|style|genre)|keep (the|this) (vibe|genre|mood)|même (genre|style|ambiance))\b")
# "Another song by Coldplay", "more from Daft Punk", "another one by them".
ANOTHER_BY = re.compile(
    r"\b(another|other|more|different|one more)\s+(\w+\s+)?(songs?|tracks?|tunes?|ones?)?\s*(by|from|of)\s+(?P<artist>[^.?!,]+)")
SAME_ARTIST_WORDS = {"them", "this artist", "this band", "the same artist", "him", "her", "this singer", "this guy",
                     "this group", "that artist", "that band", "the artist"}


def wants_same_vibe(words: str) -> bool:
    return _has(SAME_VIBE_CUE, words)


def another_by(words: str, current_artist: str | None = None) -> str | None:
    """The artist in "another song by X" (the playing artist for "by them"), else None."""
    match = ANOTHER_BY.search(words.lower())
    if not match:
        return None
    artist = re.sub(r"\s+(please|thanks|thank you|now|instead|then)\s*$", "", match.group("artist").strip())
    if artist in SAME_ARTIST_WORDS:
        return current_artist or None
    return artist or None


def wants_suggestions(words: str) -> bool:
    return _has(SUGGEST_CUE, words)


def comparison_target(words: str) -> str | None:
    """'previous' or 'current' when the words compare two songs, else None."""
    if not _has(COMPARE_CUE, words):
        return None
    text = words.lower()
    # "I prefer the previous song" -> previous; "this is better than the last one" -> current.
    if re.search(r"\b(better|prefer\w*|mieux)\b.{0,25}\bthan\b", text) and _has(PREVIOUS_REF, text.split("than", 1)[1]):
        return "current"
    return "previous" if _has(PREVIOUS_REF, text) else "current"


def route_music_action(name, words, args, current_artist=None):
    """The tool to actually run as (name, args), or None when the listener's words support no action.
    A skip or play the rules block is re-routed when the words clearly asked for something else:
    a comparison is recorded, a browsing request shows suggestions. Nothing else changes the music."""
    # "Another song by Coldplay": play that artist, even if the model chose skip or suggest (a skip
    # deliberately leaves the current artist out, so it can never answer this).
    artist = another_by(words, current_artist)
    if artist and name in ("skip_track", "suggest_tracks", "play_track") and not args.get("title"):
        return "play_track", {"artist": args.get("artist") or artist}
    # "I need something calm" asks for a change now: switch songs rather than only listing options,
    # unless the words also ask to browse ("show me", "suggest", "similar").
    if name == "suggest_tracks" and wants_next(words) and not wants_suggestions(words):
        return "skip_track", {"themes": args.get("themes") or []}
    if allows_music_action(name, words, args):
        return name, args
    if name in ("skip_track", "play_track"):
        target = comparison_target(words)
        if target:
            return "record_preference", {"preferred": target}
        if wants_suggestions(words):
            return "suggest_tracks", {"themes": args.get("themes") or []}
    return None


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
