import unittest

from realtime_voice.rules import allows_music_action, checked_sentiment, is_noise, sentiment_from_words, wants_next, wants_play


class SentimentRules(unittest.TestCase):
    def test_clear_likes(self):
        for words in ["I love this song", "I really like the drums", "this is so good", "j'adore",
                      "add it to my liked songs", "save this to my favourites", "ajoute-la à mes favoris"]:
            self.assertEqual(sentiment_from_words(words), "like", words)

    def test_clear_dislikes(self):
        for words in ["I hate this track", "this song sucks", "I don't like it", "not for me", "boring",
                      "je n'aime pas"]:
            self.assertEqual(sentiment_from_words(words), "dislike", words)

    def test_unclear_never_acts(self):
        for words in ["it feels like time is passing", "not great honestly", "holy shit this is amazing",
                      "it's not bad", "what album is this on", "I don't like the drums but I love the vocals"]:
            self.assertIsNone(sentiment_from_words(words), words)

    def test_llm_sentiment_needs_the_listeners_words(self):
        self.assertEqual(checked_sentiment("dislike", "what album is this on"), "neutral")
        self.assertEqual(checked_sentiment("like", "it feels like time is passing"), "neutral")
        self.assertEqual(checked_sentiment("dislike", "this song sucks"), "dislike")
        self.assertEqual(checked_sentiment("mixed", "I like the voice but not the drums"), "mixed")
        # The listener's clear words win over a "neutral" label from the LLM.
        self.assertEqual(checked_sentiment("neutral", "I hate this song"), "dislike")
        self.assertEqual(checked_sentiment(None, "I love it"), "like")

    def test_song_titles_are_not_opinions(self):
        self.assertEqual(checked_sentiment("dislike", "Don't play Perfect, I hate that one", ["Perfect"]), "dislike")
        self.assertEqual(checked_sentiment("like", "play Love Story", ["Love Story"]), "neutral")

    def test_criticism_of_one_part_does_not_reject_the_whole_song(self):
        self.assertEqual(checked_sentiment("neutral", "The drums sound terrible"), "mixed")
        self.assertEqual(checked_sentiment("dislike", "I hate this song because of the drums"), "dislike")


class CommandRules(unittest.TestCase):
    def test_next_needs_an_explicit_request(self):
        for words in ["next song please", "skip it", "play something else", "passe à la suivante",
                      "give me something for right now", "play me something chill"]:
            self.assertTrue(wants_next(words), words)
        self.assertFalse(wants_next("it changed my mood"))

    def test_play_needs_an_explicit_request(self):
        self.assertTrue(wants_play("play Holocene"))
        self.assertTrue(wants_play("put on the second one"))
        self.assertFalse(wants_play("I played this at my wedding"))

    def test_discovery_playback_commands_and_negation(self):
        for words in ["I need something calm", "No dude, change", "Please play a relaxing song"]:
            self.assertTrue(allows_music_action("skip_track", words, {"themes": ["calm"]}), words)
        self.assertFalse(allows_music_action("skip_track", "Don't skip this one", {}))
        self.assertFalse(allows_music_action("play_track", "Don't play this song", {}))
        self.assertTrue(allows_music_action("play_track", "The second one.", {"pick_id": "2"}))

    def test_noise_gate(self):
        for text in ["baby", "um", ""]:
            self.assertTrue(is_noise(text), text)
        for text in ["next", "skip", "I love it"]:
            self.assertFalse(is_noise(text), text)


if __name__ == "__main__":
    unittest.main()


class EndSessionRules(unittest.TestCase):
    def test_end_needs_an_explicit_request(self):
        from realtime_voice.rules import allows_music_action, wants_end
        for words in ["can you end the session", "I'm done for today", "show me the recap", "that's all for now",
                      "let's wrap up the session", "on peut terminer la session"]:
            self.assertTrue(wants_end(words), words)
        for words in ["this song feels like the end of the world", "the ending is beautiful", "stop the music"]:
            self.assertFalse(wants_end(words), words)
        self.assertFalse(allows_music_action("end_session", "what album is this", {}))


class BlendRules(unittest.TestCase):
    def test_blend_needs_someone_else_in_the_words(self):
        from realtime_voice.rules import allows_music_action, wants_blend
        for words in ["I'm with my friend Maya, she loves Khruangbin", "we both like Daft Punk", "find something for us",
                      "we're listening together", "je suis avec mon ami"]:
            self.assertTrue(wants_blend(words), words)
        for words in ["play something calm", "I love this song", "my friend told me about this song"]:
            self.assertFalse(allows_music_action("blend_tastes", words, {}), words)


class AnotherByAndVibeRules(unittest.TestCase):
    def test_another_song_by_an_artist_plays_that_artist(self):
        from realtime_voice.rules import another_by, route_music_action
        self.assertEqual(another_by("play another song from Coldplay"), "coldplay")
        self.assertEqual(another_by("give me more songs by the weeknd please"), "the weeknd")
        self.assertEqual(another_by("another one by them", current_artist="Coldplay"), "Coldplay")
        self.assertIsNone(another_by("another calm song"))
        self.assertEqual(route_music_action("skip_track", "another song of Coldplay", {}, current_artist="Coldplay"),
                         ("play_track", {"artist": "coldplay"}))

    def test_same_vibe(self):
        from realtime_voice.rules import wants_same_vibe
        for words in ["I need another song in the same vibe", "same genre please", "something similar", "more like this"]:
            self.assertTrue(wants_same_vibe(words), words)
        self.assertFalse(wants_same_vibe("I need something calm"))


class RoutingRules(unittest.TestCase):
    def test_allowed_actions_pass_through(self):
        from realtime_voice.rules import route_music_action
        self.assertEqual(route_music_action("skip_track", "skip this", {}), ("skip_track", {}))
        self.assertEqual(route_music_action("get_track_facts", "what album is this", {}), ("get_track_facts", {}))

    def test_browsing_sent_to_skip_shows_suggestions(self):
        from realtime_voice.rules import route_music_action
        self.assertEqual(route_music_action("skip_track", "Show me something similar, but calmer.", {"themes": ["calm"]}),
                         ("suggest_tracks", {"themes": ["calm"]}))

    def test_comparison_sent_to_play_is_recorded(self):
        from realtime_voice.rules import comparison_target, route_music_action
        self.assertEqual(route_music_action("play_track", "I prefer the previous song.", {"title": "Time"}),
                         ("record_preference", {"preferred": "previous"}))
        self.assertEqual(comparison_target("this one is better than the last one"), "current")
        self.assertIsNone(comparison_target("what album is this"))

    def test_unclear_words_still_do_nothing(self):
        from realtime_voice.rules import route_music_action
        self.assertIsNone(route_music_action("skip_track", "it feels like time is slipping away", {}))
        self.assertIsNone(route_music_action("play_track", "I played this at my wedding", {}))


class ChangeNowRules(unittest.TestCase):
    def test_need_something_now_switches_but_browsing_does_not(self):
        from realtime_voice.rules import route_music_action
        self.assertEqual(route_music_action("suggest_tracks", "I need something calm.", {"themes": ["calm"]}),
                         ("skip_track", {"themes": ["calm"]}))
        self.assertEqual(route_music_action("suggest_tracks", "Show me something similar, but calmer.", {"themes": ["calm"]}),
                         ("suggest_tracks", {"themes": ["calm"]}))
        self.assertEqual(route_music_action("suggest_tracks", "I want something similar", {}), ("suggest_tracks", {}))


class MomentState(unittest.TestCase):
    def test_player_state_keeps_a_valid_moment_only(self):
        from realtime_voice.browser import player_state
        base = {"track": {"id": "1", "title": "T", "artist": "A"}, "playback": "playing", "picks": []}
        self.assertEqual(player_state({**base, "moment": {"daypart": "late_night", "weekend": True}})["moment"],
                         {"daypart": "late_night", "weekend": True})
        self.assertNotIn("moment", player_state({**base, "moment": {"daypart": "teatime"}}))
        self.assertNotIn("moment", player_state(base))


class ToolSchemas(unittest.TestCase):
    def test_optional_fields_accept_null(self):
        from realtime_voice.browser import music_tool_schemas
        record = next(s for s in music_tool_schemas() if s.name == "record_preference")
        self.assertEqual(record.properties["pick_id"]["type"], ["string", "null"])
        self.assertIn(None, record.properties["sentiment"]["enum"])
