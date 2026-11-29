import unittest

from pipecat.processors.aggregators.llm_context import LLMContext

from realtime_voice.browser import VOICE_HISTORY_TURNS, confirm_playback, trim_voice_history


class VoiceHistoryTests(unittest.TestCase):
    def test_keeps_the_system_prompt_and_recent_complete_tool_exchanges(self):
        system = {"role": "system", "content": "Ragam"}
        preceding_turns = [
            [
                {"role": "user", "content": f"Turn {number}"},
                {"role": "assistant", "tool_calls": [{"id": f"call-{number}"}]},
                {"role": "tool", "tool_call_id": f"call-{number}", "content": '{"ok":true}'},
                {"role": "assistant", "content": "Done."},
            ]
            for number in range(VOICE_HISTORY_TURNS + 2)
        ]
        active_turn = [
            {"role": "user", "content": "What album is that?"},
            {"role": "assistant", "tool_calls": [{"id": "current"}]},
            {"role": "tool", "tool_call_id": "current", "content": '{"album":"Example"}'},
        ]
        history = [message for turn in preceding_turns for message in turn]
        context = LLMContext(messages=[system, *history, *active_turn])

        trim_voice_history(context)

        recent_turns = preceding_turns[-(VOICE_HISTORY_TURNS - 1):]
        recent_history = [message for turn in recent_turns for message in turn]
        self.assertEqual(context.get_messages(), [system, *recent_history, *active_turn])
        self.assertIs(context.get_messages()[0], system)


class PlaybackAcknowledgementTests(unittest.TestCase):
    def test_named_play_cannot_acknowledge_old_track(self):
        details = {"track_id": "1", "catalogue_track": {"id": "2"}}
        result = confirm_playback("play", details, {"ok": True, "track": {"id": "1"}})
        self.assertEqual(result, {"ok": False, "error": "player_changed"})

    def test_playback_and_preference_are_reported_separately(self):
        details = {"track_id": "1"}
        result = confirm_playback("reflect", details, {"ok": True, "track": {"id": "2"}, "feedback_saved": False})
        self.assertTrue(result["music_changed"])
        self.assertFalse(result["feedback_saved"])
