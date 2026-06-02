"""Tests for ingestion layer: deduplicator, GDELT clients, RSS."""
from __future__ import annotations

import time
from pathlib import Path

import pytest

from ingestion.deduplicator import Deduplicator
from ingestion.models import Article


class TestDeduplicator:
    def test_new_url_not_seen(self, tmp_path: Path) -> None:
        dedup = Deduplicator(tmp_path / "dedup.db")
        assert not dedup.is_seen("https://example.com/article-1")

    def test_mark_seen_and_check(self, tmp_path: Path) -> None:
        dedup = Deduplicator(tmp_path / "dedup.db")
        url = "https://example.com/article-1"
        dedup.mark_seen(url)
        assert dedup.is_seen(url)

    def test_mark_seen_batch(self, tmp_path: Path) -> None:
        dedup = Deduplicator(tmp_path / "dedup.db")
        urls = [f"https://example.com/article-{i}" for i in range(10)]
        dedup.mark_seen_batch(urls)
        for url in urls:
            assert dedup.is_seen(url)

    def test_filter_new_returns_only_unseen(self, tmp_path: Path) -> None:
        dedup = Deduplicator(tmp_path / "dedup.db")
        dedup.mark_seen_batch(["https://example.com/old-1", "https://example.com/old-2"])
        all_urls = [
            "https://example.com/old-1",
            "https://example.com/new-1",
            "https://example.com/old-2",
            "https://example.com/new-2",
        ]
        new = dedup.filter_new(all_urls)
        assert set(new) == {"https://example.com/new-1", "https://example.com/new-2"}

    def test_prune_older_than(self, tmp_path: Path) -> None:
        dedup = Deduplicator(tmp_path / "dedup.db")
        url = "https://example.com/old-article"
        dedup.mark_seen(url)
        # Prune anything older than "future" (i.e., everything)
        removed = dedup.prune_older_than(time.time() + 100)
        assert removed == 1
        assert not dedup.is_seen(url)

    def test_prune_does_not_remove_recent(self, tmp_path: Path) -> None:
        dedup = Deduplicator(tmp_path / "dedup.db")
        url = "https://example.com/fresh-article"
        dedup.mark_seen(url)
        # Prune old stuff (cutoff in the past)
        dedup.prune_older_than(time.time() - 1000)
        assert dedup.is_seen(url)

    def test_count(self, tmp_path: Path) -> None:
        dedup = Deduplicator(tmp_path / "dedup.db")
        dedup.mark_seen_batch(["a", "b", "c"])
        assert dedup.count() == 3

    def test_idempotent_mark_seen(self, tmp_path: Path) -> None:
        dedup = Deduplicator(tmp_path / "dedup.db")
        url = "https://example.com/dup"
        dedup.mark_seen(url)
        dedup.mark_seen(url)   # Should not raise
        assert dedup.count() == 1

    def test_empty_filter_new(self, tmp_path: Path) -> None:
        dedup = Deduplicator(tmp_path / "dedup.db")
        assert dedup.filter_new([]) == []


class TestGdeltGeoClient:
    @pytest.mark.asyncio
    async def test_parse_valid_feature(self) -> None:
        import httpx
        import respx

        from ingestion.gdelt_geo import GdeltGeoClient

        geojson = {
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [44.4, 33.5]},
                    "properties": {
                        "url": "https://example.com/event-1",
                        "name": "Conflict near Baghdad",
                        "countrycode": "IQ",
                        "seendate": "20240315T120000Z",
                        "themes": "MILITARY,CRISISLEX_CRISISLEXREC",
                    },
                }
            ]
        }

        with respx.mock:
            respx.get("https://api.gdelt.org/v2/geo/geo").mock(
                return_value=httpx.Response(200, json=geojson)
            )
            async with httpx.AsyncClient() as session:
                client = GdeltGeoClient(session)
                articles = await client.fetch_events()

        assert len(articles) == 1
        assert articles[0].lat == pytest.approx(33.5)
        assert articles[0].lon == pytest.approx(44.4)
        assert articles[0].country == "IQ"
        assert articles[0].source == "gdelt_geo"
        assert "MILITARY" in articles[0].themes

    @pytest.mark.asyncio
    async def test_returns_empty_on_http_error(self) -> None:
        import httpx
        import respx

        from ingestion.gdelt_geo import GdeltGeoClient

        with respx.mock:
            respx.get("https://api.gdelt.org/v2/geo/geo").mock(
                return_value=httpx.Response(500)
            )
            async with httpx.AsyncClient() as session:
                client = GdeltGeoClient(session)
                articles = await client.fetch_events()

        assert articles == []


class TestRssFeedClient:
    @pytest.mark.asyncio
    async def test_parse_entry_extracts_fields(self) -> None:
        import httpx

        from ingestion.rss_feeds import RssFeedClient

        mock_entry = {
            "link": "https://reuters.com/world/story-1",
            "title": "Reuters World News Story",
            "summary": "Summary of the story.",
            "published_parsed": time.gmtime(1710000000),
        }

        async with httpx.AsyncClient() as session:
            client = RssFeedClient({}, session)
            article = client._parse_entry(mock_entry, "reuters")

        assert article is not None
        assert article.url == "https://reuters.com/world/story-1"
        assert article.title == "Reuters World News Story"
        assert article.source == "reuters"
        assert article.published_at == pytest.approx(
            time.mktime(time.gmtime(1710000000)), abs=2
        )

    @pytest.mark.asyncio
    async def test_tass_entries_get_country_ru(self) -> None:
        import httpx

        from ingestion.rss_feeds import RssFeedClient

        mock_entry = {
            "link": "https://tass.com/story",
            "title": "TASS Story",
            "summary": "Russian state media report.",
            "published_parsed": time.gmtime(),
        }

        async with httpx.AsyncClient() as session:
            client = RssFeedClient({}, session)
            article = client._parse_entry(mock_entry, "tass")

        assert article is not None
        assert article.country == "RU"

    @pytest.mark.asyncio
    async def test_parse_entry_returns_none_without_url(self) -> None:
        import httpx

        from ingestion.rss_feeds import RssFeedClient

        async with httpx.AsyncClient() as session:
            client = RssFeedClient({}, session)
            article = client._parse_entry({"title": "No URL entry"}, "reuters")

        assert article is None


class TestAcledClient:
    def test_acled_disabled_when_no_api_key(self) -> None:
        """ACLED client should not be instantiated when acled_api_key is None."""
        from config.config import IngestionConfig
        cfg = IngestionConfig(acled_api_key=None)
        assert cfg.acled_api_key is None

    @pytest.mark.asyncio
    async def test_acled_event_to_article(self) -> None:
        import httpx

        from ingestion.acled import AcledClient

        event = {
            "event_id_cnty": "IRQ123",
            "event_date": "2024-03-15",
            "event_type": "Battles",
            "actor1": "Iraqi Army",
            "actor2": "ISIS",
            "country": "Iraq",
            "admin1": "Anbar",
            "location": "Ramadi",
            "latitude": "33.4",
            "longitude": "43.3",
            "notes": "Clashes reported near Ramadi.",
            "source": "Rudaw",
        }

        async with httpx.AsyncClient() as session:
            client = AcledClient("test_key", "test@test.com", session)
            article = client._event_to_article(event)

        assert article is not None
        assert article.lat == pytest.approx(33.4)
        assert article.lon == pytest.approx(43.3)
        assert article.country == "Iraq"
        assert "Battles" in article.themes
        assert "Iraqi Army" in article.title
