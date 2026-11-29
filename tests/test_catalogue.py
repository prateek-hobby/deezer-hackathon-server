import unittest

import httpx

from realtime_voice.catalogue import catalogue_facts, playable_match, search_catalogue


class CatalogueToolsTests(unittest.IsolatedAsyncioTestCase):
    async def test_artist_only_selects_playable_track_by_requested_artist(self):
        def catalogue(request):
            self.assertEqual(request.url.path, "/catalog/search")
            self.assertIn(request.url.params["q"], ("Ed Sheeran", "Shivers Ed Sheeran", "Unlisted Song Ed Sheeran"))
            return httpx.Response(200, json={"tracks": [
                {"id": "1", "title": "Bam Bam (feat. Ed Sheeran)", "artist": "Camila Cabello", "preview": "audio"},
                {"id": "2", "title": "Shivers", "artist": "Ed Sheeran", "preview": None},
                {"id": "3", "title": "Perfect", "artist": "ED SHEERAN", "preview": "audio"},
            ]})

        async with httpx.AsyncClient(base_url="http://localhost:3000", transport=httpx.MockTransport(catalogue)) as client:
            match = await playable_match(client, "", "Ed Sheeran")
            self.assertEqual(match["track"]["id"], "3")
            self.assertEqual((await playable_match(client, "Shivers", "Ed Sheeran"))["error"],
                             "catalogue_preview_unavailable")
            self.assertEqual((await playable_match(client, "Unlisted Song", "Ed Sheeran"))["error"],
                             "no_catalogue_match")
            search = await search_catalogue(client, "", "Ed Sheeran")
            self.assertEqual([(t["id"], t["preview_available"]) for t in search["tracks"]],
                             [("2", False), ("3", True)])

    async def test_facts_use_flask_and_distinguish_missing_data_from_failure(self):
        def catalogue(request):
            if request.url.path == "/catalog/track/3":
                self.assertEqual(request.url.params["artist"], "1")
                return httpx.Response(200, json={"title": "Perfect", "album": "÷"})
            return httpx.Response(502)

        async with httpx.AsyncClient(base_url="http://localhost:3000", transport=httpx.MockTransport(catalogue)) as client:
            facts = await catalogue_facts(client, "3", True)
            self.assertEqual(facts["facts"]["album"], "÷")
            self.assertEqual((await catalogue_facts(client, "4", False))["error"], "catalogue_unavailable")
            self.assertEqual((await catalogue_facts(client, "unknown", False))["error"], "no_catalogue_match")
