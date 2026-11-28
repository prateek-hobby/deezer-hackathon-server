"""Minimal raw-PCM + JSON serializer for the loopback WebSocket experiment."""

from __future__ import annotations

import json
from typing import Any

from pipecat.frames.frames import (
    AudioRawFrame,
    Frame,
    InputAudioRawFrame,
    InputTransportMessageFrame,
    InterruptionFrame,
    OutputAudioRawFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer

from . import INPUT_SAMPLE_RATE


class RagamFrameSerializer(FrameSerializer):
    """Binary messages are PCM16 mono; text messages are versioned controls."""

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            return json.dumps(frame.message, separators=(",", ":"))
        if isinstance(frame, InterruptionFrame):
            return json.dumps({"protocol": "ragam.voice.v1", "type": "response_cancelled"})
        if isinstance(frame, (OutputAudioRawFrame, AudioRawFrame)):
            return frame.audio
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, (bytes, bytearray)):
            if not data or len(data) % 2:
                return None
            return InputAudioRawFrame(bytes(data), INPUT_SAMPLE_RATE, 1)
        try:
            message: Any = json.loads(data)
        except (TypeError, ValueError):
            return None
        if not isinstance(message, dict) or not isinstance(message.get("type"), str):
            return None
        return InputTransportMessageFrame(message=message)
