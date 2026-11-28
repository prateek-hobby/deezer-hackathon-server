"""A bounded loudness estimate for the current live speech turn."""
import math

import numpy as np
from pipecat.frames.frames import InputAudioRawFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class VoiceEnergy(FrameProcessor):
    def __init__(self):
        super().__init__()
        self.active = False
        self._seconds = 0
        self._speech_seconds = 0
        self._weighted_db = 0

    def start_turn(self):
        self.active = True
        self._seconds = self._speech_seconds = self._weighted_db = 0

    def finish_turn(self):
        self.active = False
        if self._speech_seconds < 0.25:
            return None
        mean_db = self._weighted_db / self._speech_seconds
        return round(max(0, min(1, (mean_db + 40) / 25)), 3)

    async def process_frame(self, frame, direction):
        await super().process_frame(frame, direction)
        if (self.active and direction == FrameDirection.DOWNSTREAM
                and isinstance(frame, InputAudioRawFrame) and frame.sample_rate
                and self._seconds < 15 and len(frame.audio) >= 2 and len(frame.audio) % 2 == 0):
            samples = np.frombuffer(frame.audio, dtype='<i2').astype(np.float32) / 32768
            seconds = min(15 - self._seconds, samples.size / (frame.sample_rate * frame.num_channels))
            self._seconds += seconds
            db = 10 * math.log10(float((samples ** 2).mean()) + 1e-9)
            if db > -48:
                self._weighted_db += db * seconds
                self._speech_seconds += seconds
        await self.push_frame(frame, direction)
