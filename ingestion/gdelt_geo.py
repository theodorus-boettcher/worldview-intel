"""
GDELT GEO API client.

Fetches geographic event locations as GeoJSON and converts them to Articles.
Events come with precise lat/lon and a snippet/title — no full article body.
Full-text enrichment is the responsibility of the DOC client.
"""
from __future__ import annotations

import logging
import time
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from ingestion.models import Article

logger = logging.getLogger(__name__)

BASE_URL = "https://api.gdelt.org/v2/geo/geo"


class GdeltGeoClient:
    def __init__(self, session: httpx.AsyncClient) -> None:
        self._session = session

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def fetch_events(
        self,
        timespan: str = "15m",
        maxrows: int = 250,
    ) -> list[Article]:
        params = {
            "query": "conflict OR military OR war OR protest OR attack",
            "timespan": timespan,
            "maxrows": maxrows,
            "format": "GeoJSON",
        }
        try:
            resp = await self._session.get(BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("GDELT GEO fetch failed: %s", exc)
            return []

        features = data.get("features") or []
        articles: list[Article] = []
        for feat in features:
            article = self._parse_feature(feat)
            if article:
                articles.append(article)

        logger.info("GDELT GEO: fetched %d events", len(articles))
        return articles

    def _parse_feature(self, feature: dict[str, Any]) -> Article | None:
        try:
            props = feature.get("properties") or {}
            geom = feature.get("geometry") or {}
            coords = geom.get("coordinates")

            url = props.get("url") or props.get("shareimage") or ""
            if not url:
                return None

            title = props.get("name") or props.get("title") or "(no title)"
            body = props.get("excerpt") or props.get("name") or title

            lon, lat = None, None
            if coords and len(coords) >= 2:
                lon, lat = float(coords[0]), float(coords[1])

            country = props.get("countrycode") or props.get("country") or None
            pub_str = props.get("seendate") or props.get("dateadded") or ""
            published_at = _parse_gdelt_date(pub_str) or time.time()

            return Article(
                url=url,
                title=title,
                body=body,
                source="gdelt_geo",
                published_at=published_at,
                lat=lat,
                lon=lon,
                country=country,
                themes=props.get("themes", "").split(",") if props.get("themes") else [],
                raw_metadata=props,
            )
        except Exception as exc:
            logger.debug("Could not parse GDELT GEO feature: %s", exc)
            return None


def _parse_gdelt_date(s: str) -> float | None:
    """Parse GDELT date strings like '20240315T120000Z' or '2024-03-15'."""
    if not s:
        return None
    import datetime
    formats = [
        "%Y%m%dT%H%M%SZ",
        "%Y%m%d%H%M%S",
        "%Y-%m-%dT%H:%M:%SZ",
        "%Y-%m-%d",
    ]
    for fmt in formats:
        try:
            dt = datetime.datetime.strptime(s[:len(fmt)], fmt)
            return dt.replace(tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            continue
    return None
