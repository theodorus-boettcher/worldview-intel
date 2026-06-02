"""
ACLED (Armed Conflict Location & Event Data) API client.

Optional source — disabled when ACLED_API_KEY is not set.
Provides precise lat/lon for conflict events worldwide.
Requires free registration at https://acleddata.com/register/
"""
from __future__ import annotations

import datetime
import logging
import time

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from ingestion.models import Article

logger = logging.getLogger(__name__)

BASE_URL = "https://api.acleddata.com/acled/read"

_DEFAULT_EVENT_TYPES = [
    "Battles",
    "Explosions/Remote violence",
    "Violence against civilians",
    "Protests",
    "Riots",
]


class AcledClient:
    def __init__(
        self,
        api_key: str,
        email: str,
        session: httpx.AsyncClient,
    ) -> None:
        self._api_key = api_key
        self._email = email
        self._session = session

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    async def fetch_recent_events(
        self,
        days_back: int = 1,
        limit: int = 500,
        event_types: list[str] | None = None,
    ) -> list[Article]:
        since = (datetime.date.today() - datetime.timedelta(days=days_back)).isoformat()
        types = event_types or _DEFAULT_EVENT_TYPES

        articles: list[Article] = []
        page = 1

        while True:
            params = {
                "key": self._api_key,
                "email": self._email,
                "event_date": since,
                "event_date_where": ">=",
                "event_type": "|".join(types),
                "limit": limit,
                "page": page,
                "fields": "event_date|event_type|actor1|actor2|country|admin1|location|latitude|longitude|notes|source",
            }
            try:
                resp = await self._session.get(BASE_URL, params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()
            except Exception as exc:
                logger.warning("ACLED fetch page %d failed: %s", page, exc)
                break

            events = data.get("data") or []
            if not events:
                break

            for event in events:
                article = self._event_to_article(event)
                if article:
                    articles.append(article)

            if len(events) < limit:
                break
            page += 1

        logger.info("ACLED: fetched %d events", len(articles))
        return articles

    def _event_to_article(self, event: dict) -> Article | None:
        try:
            lat_str = event.get("latitude") or ""
            lon_str = event.get("longitude") or ""
            lat = float(lat_str) if lat_str else None
            lon = float(lon_str) if lon_str else None

            actor1 = event.get("actor1") or "Unknown"
            actor2 = event.get("actor2") or ""
            event_type = event.get("event_type") or "Conflict event"
            location = event.get("location") or event.get("admin1") or ""
            country = event.get("country") or None
            notes = event.get("notes") or ""
            source = event.get("source") or "ACLED"
            date_str = event.get("event_date") or ""

            published_at: float = time.time()
            if date_str:
                try:
                    dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")
                    published_at = dt.replace(tzinfo=datetime.timezone.utc).timestamp()
                except ValueError:
                    pass

            actors = f"{actor1} vs {actor2}".strip(" vs") if actor2 else actor1
            title = f"{event_type}: {actors} in {location}, {country}"
            body = f"{event_type}: {actors} in {location}. {notes}"

            # Use a stable URL-like identifier
            url = (
                f"https://acleddata.com/events/{event.get('event_id_cnty', '')}/"
                f"{date_str}/{location.replace(' ', '-').lower()}"
            )

            return Article(
                url=url,
                title=title,
                body=body,
                source="acled",
                published_at=published_at,
                lat=lat,
                lon=lon,
                country=country,
                themes=[event_type],
                raw_metadata=event,
            )
        except Exception as exc:
            logger.debug("ACLED event parse failed: %s", exc)
            return None
