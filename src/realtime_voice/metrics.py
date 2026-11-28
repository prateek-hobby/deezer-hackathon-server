"""Compact per-turn timing without conversation-content logging."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

LOG = logging.getLogger("ragam.realtime_voice")


@dataclass
class TurnMetrics:
    turn_id: int = 0
    response_generation: int = 0
    marks: dict[str, float] = field(default_factory=dict)

    def mark(self, name: str) -> float:
        value = time.monotonic()
        self.marks[name] = value
        return value

    def elapsed_ms(self, start: str, end: str) -> float | None:
        if start not in self.marks or end not in self.marks:
            return None
        return round((self.marks[end] - self.marks[start]) * 1000, 1)

    def report(self) -> None:
        values = {
            "speech_to_transcript_ms": self.elapsed_ms("speech_ended", "transcript_final"),
            "transcript_to_model_ms": self.elapsed_ms("transcript_final", "model_output"),
            "model_to_audio_ms": self.elapsed_ms("model_output", "audio_started"),
            "speech_to_audio_ms": self.elapsed_ms("speech_ended", "audio_started"),
        }
        LOG.info("turn=%s timings=%s", self.turn_id, values)
