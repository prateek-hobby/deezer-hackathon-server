import unittest

from realtime_voice.rules import checked_sentiment, is_noise, sentiment_from_words, validated_music_action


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


class MusicArgumentValidation(unittest.TestCase):
    def test_artist_and_named_track_requests_are_preserved(self):
        for args in ({"artist": "Whitney Houston"}, {"title": "I Have Nothing", "artist": "Whitney Houston"},
                     {"pick_id": "123"}, {}):
            self.assertEqual(validated_music_action("play_track", args), ("play_track", args))

    def test_selected_actions_are_not_reclassified_by_a_second_router(self):
        for name, args in (("suggest_tracks", {"themes": ["calm"], "similar": True}),
                           ("skip_track", {"themes": ["calm"]}),
                           ("record_preference", {"sentiment": "like"}),
                           ("end_session", {})):
            self.assertEqual(validated_music_action(name, args), (name, args))

    def test_malformed_actions_cannot_reach_the_player(self):
        for name, args in (("invented_tool", {}), ("play_track", []),
                           ("play_track", {"artist": ["Whitney Houston"]}),
                           ("skip_track", {"themes": "calm"}),
                           ("suggest_tracks", {"similar": "yes"})):
            self.assertIsNone(validated_music_action(name, args))

    def test_noise_gate(self):
        for text in ["baby", "um", ""]:
            self.assertTrue(is_noise(text), text)
        for text in ["next", "skip", "I love it"]:
            self.assertFalse(is_noise(text), text)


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
