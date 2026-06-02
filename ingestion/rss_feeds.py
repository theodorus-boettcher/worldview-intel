"""
RSS feed ingestion client.

Polls Reuters, AP, Al Jazeera, TASS, and BBC World Service feeds.
Uses feedparser for entry parsing and trafilatura for full-text extraction.
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx

from ingestion.models import Article

logger = logging.getLogger(__name__)


class RssFeedClient:
    def __init__(
        self,
        feeds: dict[str, str],
        session: httpx.AsyncClient,
        full_text_semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self._feeds = feeds
        self._session = session
        self._sem = full_text_semaphore or asyncio.Semaphore(10)

    async def fetch_all(self) -> list[Article]:
        results = await asyncio.gather(
            *(self.fetch_feed(name, url) for name, url in self._feeds.items()),
            return_exceptions=True,
        )
        articles: list[Article] = []
        for name, result in zip(self._feeds.keys(), results):
            if isinstance(result, Exception):
                logger.warning("RSS feed '%s' failed: %s", name, result)
            else:
                articles.extend(result)  # type: ignore[arg-type]
        logger.info("RSS: fetched %d total articles across %d feeds", len(articles), len(self._feeds))
        return articles

    async def fetch_feed(self, name: str, url: str) -> list[Article]:
        try:
            parsed = await asyncio.get_event_loop().run_in_executor(
                None, _parse_feed, url
            )
        except Exception as exc:
            logger.warning("feedparser error for '%s': %s", name, exc)
            return []

        entries = parsed.get("entries") or []
        articles = [a for a in (self._parse_entry(e, name) for e in entries) if a]

        # Fetch full text concurrently
        enriched = await asyncio.gather(
            *(self._fetch_full_text(a) for a in articles),
            return_exceptions=False,
        )
        return list(enriched)

    def _parse_entry(self, entry: Any, source: str) -> Article | None:
        try:
            url = entry.get("link") or entry.get("id") or ""
            if not url:
                return None
            title = entry.get("title") or "(no title)"
            summary = entry.get("summary") or entry.get("description") or title

            # Parse timestamp
            published_at: float
            time_tuple = entry.get("published_parsed") or entry.get("updated_parsed")
            if time_tuple:
                published_at = time.mktime(time_tuple)
            else:
                published_at = time.time()

            # TASS articles are explicitly Russian-origin
            country: str | None = "RU" if source == "tass" else None

            return Article(
                url=url,
                title=title,
                body=summary,
                source=source,
                published_at=published_at,
                lat=None,
                lon=None,
                country=country,
                themes=[],
                raw_metadata=dict(entry),
            )
        except Exception as exc:
            logger.debug("RSS entry parse failed (%s): %s", source, exc)
            return None

    async def _fetch_full_text(self, article: Article) -> Article:
        async with self._sem:
            try:
                text = await asyncio.get_event_loop().run_in_executor(
                    None, _extract_text, article.url
                )
                if text and len(text) > 100:
                    article.body = text
            except Exception as exc:
                logger.debug("Full-text fetch failed for %s: %s", article.url, exc)
        return article


def _parse_feed(url: str) -> dict:
    """Synchronous feedparser call, safe for executor."""
    import feedparser
    return feedparser.parse(url)


def _extract_text(url: str) -> str | None:
    """Synchronous full-text extraction via trafilatura."""
    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(downloaded, include_comments=False)
            if text:
                return text
    except Exception:
        pass
    return None
