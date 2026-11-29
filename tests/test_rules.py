import unittest

from realtime_voice.rules import checked_sentiment, is_noise, sentiment_from_words, wants_next, wants_play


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


class CommandRules(unittest.TestCase):
    def test_next_needs_an_explicit_request(self):
        for words in ["next song please", "skip it", "play something else", "passe à la suivante"]:
            self.assertTrue(wants_next(words), words)
        self.assertFalse(wants_next("it changed my mood"))

    def test_play_needs_an_explicit_request(self):
        self.assertTrue(wants_play("play Holocene"))
        self.assertTrue(wants_play("put on the second one"))
        self.assertFalse(wants_play("I played this at my wedding"))

    def test_noise_gate(self):
        for text in ["baby", "um", ""]:
            self.assertTrue(is_noise(text), text)
        for text in ["next", "skip", "I love it"]:
            self.assertFalse(is_noise(text), text)


if __name__ == "__main__":
    unittest.main()
