import asyncio
import json
import unittest
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from pipecat.frames.frames import InputAudioRawFrame, InputTransportMessageFrame, OutputAudioRawFrame, OutputTransportMessageFrame

from realtime_voice.config import Settings
from realtime_voice.server import create_app
from realtime_voice.sessions import TicketStore
from realtime_voice.transport import RagamFrameSerializer
from realtime_voice.voice_energy import VoiceEnergy
from pipecat.processors.frame_processor import FrameDirection


class TicketTests(unittest.TestCase):
    def test_ticket_is_single_use_and_busy_is_bounded(self):
        store = TicketStore(clock=lambda: 10.0)
        token, session, _ = store.issue({"id": "1", "title": "Time", "artist": "Pink Floyd"}, "en", True)
        self.assertEqual(store.redeem(token), session)
        self.assertIsNone(store.redeem(token))
        with self.assertRaises(RuntimeError):
            store.issue({"id": "2", "title": "B", "artist": "A"}, "en", True)

    def test_same_owner_can_replace_a_stale_pending_ticket(self):
        store = TicketStore(clock=lambda: 10.0)
        first, _, _ = store.issue({"id": "1", "title": "A", "artist": "B"}, "en", True, "browser-a")
        self.assertTrue(first)
        self.assertEqual(store.replace_owner("browser-a"), [])
        second, _, _ = store.issue({"id": "2", "title": "C", "artist": "D"}, "en", True, "browser-a")
        self.assertNotEqual(first, second)


class SerializerTests(unittest.IsolatedAsyncioTestCase):
    async def test_audio_and_control_frames(self):
        serializer = RagamFrameSerializer()
        audio = await serializer.deserialize(b"\x00\x00" * 320)
        self.assertIsInstance(audio, InputAudioRawFrame)
        self.assertEqual((audio.sample_rate, audio.num_channels), (16000, 1))
        control = await serializer.deserialize(json.dumps({"type": "bye"}))
        self.assertIsInstance(control, InputTransportMessageFrame)
        self.assertEqual(control.message["type"], "bye")
        audio_payload = await serializer.serialize(OutputAudioRawFrame(b"x", 48000, 1))
        self.assertEqual(audio_payload[:4], b"RAGM")
        self.assertEqual(audio_payload[12:], b"x")
        payload = await serializer.serialize(OutputTransportMessageFrame({"type": "ready"}))
        self.assertEqual(json.loads(payload)["type"], "ready")


class VoiceEnergyTests(unittest.IsolatedAsyncioTestCase):
    async def test_speech_loudness_is_optional_and_resets_per_turn(self):
        processor = VoiceEnergy()
        processor.push_frame = AsyncMock()

        async def add_level(level):
            frame = InputAudioRawFrame(level.to_bytes(2, "little", signed=True) * 4800, 16000, 1)
            await processor.process_frame(frame, FrameDirection.DOWNSTREAM)

        processor.start_turn()
        await add_level(0)
        self.assertIsNone(processor.finish_turn())
        processor.start_turn()
        await add_level(680)
        quiet = processor.finish_turn()
        processor.start_turn()
        await add_level(3600)
        loud = processor.finish_turn()
        self.assertGreater(loud, quiet)
        processor.start_turn()
        self.assertIsNone(processor.finish_turn())


class HTTPTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(
            gradium_api_key="g",
            gradium_voice_id="",
            llm_base_url="https://llm.example/v1/chat/completions",
            llm_api_key="l",
            llm_model="m",
            service_token="sixteen-character-token",
        )
        self.client = TestClient(create_app(self.settings))

    def test_health_and_authenticated_issue(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        body = {"track": {"id": "1", "title": "Time", "artist": "Pink Floyd"}, "lang": "en", "speak": True}
        self.assertEqual(self.client.post("/internal/sessions", json=body).status_code, 403)
        response = self.client.post("/internal/sessions", json=body, headers={
            "Authorization": "Bearer sixteen-character-token", "X-Ragam-Session": "browser-a"})
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["protocol"], "ragam.voice.v1")
        self.assertTrue(data["ticket"])
        second = self.client.post("/internal/sessions", json=body, headers={
            "Authorization": "Bearer sixteen-character-token", "X-Ragam-Session": "browser-a"})
        self.assertEqual(second.status_code, 200)

    def test_webrtc_signaling_requires_service_credentials_and_owner(self):
        route = "/internal/webrtc"
        self.assertEqual(self.client.post(route, json={}).status_code, 403)
        headers = {"Authorization": "Bearer sixteen-character-token", "X-Ragam-Owner": "f" * 64}
        self.assertEqual(self.client.post(route, headers=headers, json={}).status_code, 400)
        response = self.client.request("DELETE", route, headers=headers, json={
            "attempt": "c72ee4c8-f3c9-4869-b82c-dc19b753efb7",
        })
        self.assertEqual(response.json(), {"released": False})

    def test_invalid_body_rejected(self):
        response = self.client.post("/internal/sessions", json={}, headers={"Authorization": "Bearer sixteen-character-token"})
        self.assertEqual(response.status_code, 400)
        self.assertEqual(self.client.delete("/internal/sessions/unused").status_code, 403)

    def test_websocket_requires_origin_and_single_use_ticket(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/ws", headers={"origin": "http://evil.test"}):
                pass
        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/ws", headers={"origin": "http://localhost:3000"}) as socket:
                socket.send_text(json.dumps({"type": "hello", "ticket": "expired"}))
                socket.receive_text()
