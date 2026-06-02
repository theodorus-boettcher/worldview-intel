"""
Geotagging pipeline.

Priority:
  1. Article already has lat/lon → confidence=1.0, no processing needed.
  2. spaCy GPE NER → geocode most frequent GPE via Nominatim.
  3. article.country ISO-2 code → country centroid lookup.
  4. Nothing → lat/lon remain None.

Nominatim has a 1 req/s rate limit. We use a TTLCache keyed on
lowercase place name and rate-limit with a threading.Semaphore.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from cachetools import TTLCache

from ingestion.models import Article

logger = logging.getLogger(__name__)

_CENTROIDS_PATH = Path(__file__).parent.parent / "config" / "country_centroids.json"
_CACHE_TTL = 86400   # 24 hours
_CACHE_MAX = 5000


@dataclass
class GeoTag:
    lat: float | None
    lon: float | None
    country: str | None
    confidence: float   # 0.0 – 1.0


class GeoTagger:
    def __init__(self) -> None:
        self._nlp = None
        self._nlp_lock = threading.Lock()
        self._geo_cache: TTLCache = TTLCache(maxsize=_CACHE_MAX, ttl=_CACHE_TTL)
        self._nominatim_lock = threading.Semaphore(1)   # 1 req at a time
        self._centroids = _load_centroids()

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def tag(self, article: Article) -> GeoTag:
        # 1. Already geotagged
        if article.lat is not None and article.lon is not None:
            return GeoTag(
                lat=article.lat,
                lon=article.lon,
                country=article.country,
                confidence=1.0,
            )

        # 2. NER → geocode
        tag = self._extract_via_ner(article)
        if tag and tag.lat is not None:
            return tag

        # 3. Country centroid fallback
        if article.country:
            centroid = self._centroid_for_country(article.country)
            if centroid:
                return GeoTag(lat=centroid[0], lon=centroid[1], country=article.country, confidence=0.3)

        return GeoTag(lat=None, lon=None, country=article.country, confidence=0.0)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _load_nlp(self):
        with self._nlp_lock:
            if self._nlp is None:
                try:
                    import spacy
                    self._nlp = spacy.load("en_core_web_sm")
                except Exception as exc:
                    logger.warning("spaCy model not available: %s", exc)
                    self._nlp = False   # sentinel so we don't retry

    def _extract_via_ner(self, article: Article) -> GeoTag | None:
        self._load_nlp()
        if not self._nlp:
            return None

        text = (article.title or "") + " " + (article.body or "")[:2000]
        doc = self._nlp(text)
        gpe_counts: dict[str, int] = {}
        for ent in doc.ents:
            if ent.label_ == "GPE":
                key = ent.text.strip().lower()
                gpe_counts[key] = gpe_counts.get(key, 0) + 1

        if not gpe_counts:
            return None

        # Take the most-mentioned GPE
        top_place = max(gpe_counts, key=lambda k: gpe_counts[k])
        coords = self._geocode(top_place)
        if coords:
            return GeoTag(lat=coords[0], lon=coords[1], country=article.country, confidence=0.6)
        return None

    def _geocode(self, place_name: str) -> tuple[float, float] | None:
        key = place_name.lower().strip()
        cached = self._geo_cache.get(key)
        if cached is not None:
            return cached

        # Rate-limit to 1 req/s
        with self._nominatim_lock:
            try:
                from geopy.geocoders import Nominatim
                geocoder = Nominatim(user_agent="worldview-intel/1.0")
                location = geocoder.geocode(key, timeout=5)
                if location:
                    result = (location.latitude, location.longitude)
                    self._geo_cache[key] = result
                    return result
            except Exception as exc:
                logger.debug("Nominatim geocode failed for '%s': %s", key, exc)
            finally:
                time.sleep(1.1)   # Nominatim 1 req/s limit

        self._geo_cache[key] = None   # type: ignore[assignment]
        return None

    def _centroid_for_country(self, country: str) -> tuple[float, float] | None:
        # Try ISO-2 first, then name match
        upper = country.upper()
        entry = self._centroids.get(upper)
        if not entry:
            # Fuzzy match by name
            for code, data in self._centroids.items():
                if data.get("name", "").lower() == country.lower():
                    entry = data
                    break
        if entry:
            return (entry["lat"], entry["lon"])
        return None


def _load_centroids() -> dict:
    try:
        with open(_CENTROIDS_PATH) as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("Could not load country centroids: %s", exc)
        return {}
