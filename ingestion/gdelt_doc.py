"""
GDELT DOC API client.

Fetches articles filtered by conflict/military/diplomatic themes and
enriches them with full text via trafilatura (fallback: newspaper3k).
"""
from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from ingestion.models import Article

logger = logging.getLogger(__name__)

BASE_URL = "https://api.gdelt.org/v2/doc/doc"
_ENGLISH_ONLY = True


class GdeltDocClient:
    def __init__(
        self,
        session: httpx.AsyncClient,
        themes: list[str],
        full_text_semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self._session = session
        self._themes = themes
        self._sem = full_text_semaphore or asyncio.Semaphore(10)

    @property
    def _theme_query(self) -> str:
        return " OR ".join(f"theme:{t}" for t in self._themes)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def fetch_articles(
        self,
        timespan: str = "15m",
        maxrecords: int = 250,
    ) -> list[Article]:
        params = {
            "query": self._theme_query,
            "mode": "ArtList",
            "maxrecords": maxrecords,
            "timespan": timespan,
            "sort": "DateDesc",
            "format": "json",
        }
        try:
            resp = await self._session.get(BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("GDELT DOC fetch failed: %s", exc)
            return []

        raw_articles = data.get("articles") or []
        if _ENGLISH_ONLY:
            raw_articles = [a for a in raw_articles if a.get("language", "English") == "English"]

        articles = [a for a in (self._parse_article(r) for r in raw_articles) if a]
        logger.info("GDELT DOC: %d articles (before full-text)", len(articles))

        # Enrich with full text concurrently
        enriched = await asyncio.gather(
            *(self._enrich_with_full_text(a) for a in articles),
            return_exceptions=False,
        )
        return list(enriched)

    def _parse_article(self, raw: dict[str, Any]) -> Article | None:
        url = raw.get("url") or raw.get("sourceurl")
        if not url:
            return None
        title = raw.get("title") or "(no title)"
        body = title   # placeholder until full-text fetch

        from ingestion.gdelt_geo import _parse_gdelt_date
        published_at = _parse_gdelt_date(raw.get("seendate", "")) or time.time()

        country = raw.get("sourcecountry") or raw.get("countrycode") or None
        themes_str = raw.get("themes") or raw.get("theme") or ""
        themes = [t.strip() for t in themes_str.split(",") if t.strip()] if themes_str else []

        return Article(
            url=url,
            title=title,
            body=body,
            source="gdelt_doc",
            published_at=published_at,
            lat=None,
            lon=None,
            country=country,
            themes=themes,
            raw_metadata=raw,
        )

    async def _enrich_with_full_text(self, article: Article) -> Article:
        async with self._sem:
            try:
                text = await asyncio.get_event_loop().run_in_executor(
                    None, _fetch_full_text, article.url
                )
                if text and len(text) > 100:
                    article.body = text
            except Exception as exc:
                logger.debug("Full-text fetch failed for %s: %s", article.url, exc)
        return article


def _fetch_full_text(url: str) -> str | None:
    """Synchronous full-text extraction. Runs in thread executor."""
    try:
        import trafilatura
        downloaded = trafilatura.fetch_url(url)
        if downloaded:
            text = trafilatura.extract(downloaded, include_comments=False)
            if text:
                return text
    except Exception:
        pass

    # Fallback: newspaper3k
    try:
        from newspaper import Article as NpArticle
        a = NpArticle(url)
        a.download()
        a.parse()
        if a.text:
            return a.text
    except Exception:
        pass

    return None
