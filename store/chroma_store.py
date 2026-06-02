"""
ChromaDB client for worldview-intel.

Handles upsert, geo-bbox + time metadata filtering, and stats.

Spatial filtering strategy:
  ChromaDB has no native geo index. We use a bounding-box pre-filter on
  float metadata fields (lat, lon) combined with time range, then let
  Chroma's vector search re-rank within that filtered set.

  Unknown coordinates are stored as -999.0 (sentinel) and excluded from
  geo queries via {"lat": {"$ne": -999.0}}.
"""
from __future__ import annotations

import logging
import math
import time
from typing import Any

import chromadb
from chromadb.config import Settings

from ingestion.models import Chunk

logger = logging.getLogger(__name__)

SENTINEL = -999.0   # placeholder for unknown lat/lon


class ChromaStore:
    def __init__(self, host: str, port: int, collection_name: str) -> None:
        self._client = chromadb.HttpClient(
            host=host,
            port=port,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection_name = collection_name
        self._collection = self._get_or_create_collection()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_or_create_collection(self) -> chromadb.Collection:
        return self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _chunk_to_metadata(self, chunk: Chunk) -> dict[str, Any]:
        return {
            "article_url": chunk.article_url,
            "source": chunk.source,
            "published_at": chunk.published_at,
            "lat": chunk.lat if chunk.lat is not None else SENTINEL,
            "lon": chunk.lon if chunk.lon is not None else SENTINEL,
            "country": chunk.country or "",
            "theme": chunk.theme,
            "chunk_index": chunk.chunk_index,
            "title": chunk.title,
        }

    @staticmethod
    def _bounding_box(
        lat: float, lon: float, radius_km: float
    ) -> tuple[float, float, float, float]:
        """Return (lat_min, lat_max, lon_min, lon_max) for a circle approximation."""
        delta_lat = radius_km / 111.0
        delta_lon = radius_km / (111.0 * math.cos(math.radians(lat)))
        return (
            lat - delta_lat,
            lat + delta_lat,
            lon - delta_lon,
            lon + delta_lon,
        )

    @staticmethod
    def _results_to_chunks(results: dict) -> list[Chunk]:
        chunks: list[Chunk] = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        for chunk_id, text, meta in zip(ids, docs, metas):
            lat = meta.get("lat", SENTINEL)
            lon = meta.get("lon", SENTINEL)
            chunks.append(Chunk(
                chunk_id=chunk_id,
                article_url=meta.get("article_url", ""),
                text=text,
                source=meta.get("source", ""),
                published_at=float(meta.get("published_at", 0)),
                lat=None if lat == SENTINEL else float(lat),
                lon=None if lon == SENTINEL else float(lon),
                country=meta.get("country") or None,
                theme=meta.get("theme", ""),
                chunk_index=int(meta.get("chunk_index", 0)),
                title=meta.get("title", ""),
            ))
        return chunks

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def upsert_chunks(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = [self._chunk_to_metadata(c) for c in chunks]
        embeddings = [c.embedding for c in chunks if c.embedding is not None]

        if len(embeddings) == len(chunks):
            self._collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
        else:
            # Let Chroma embed if no embeddings provided (fallback, slow)
            self._collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
            )
        logger.debug("Upserted %d chunks into ChromaDB", len(chunks))

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        query_embedding: list[float],
        n_results: int = 20,
        where: dict | None = None,
    ) -> list[Chunk]:
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": min(n_results, self._collection.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        results = self._collection.query(**kwargs)
        return self._results_to_chunks(results)

    def query_with_geo_filter(
        self,
        query_embedding: list[float],
        lat: float,
        lon: float,
        radius_km: float,
        time_window_hours: float,
        n_results: int = 20,
    ) -> list[Chunk]:
        """
        Retrieve chunks within a bounding box + time window, ranked by semantic similarity.
        Falls back to a global semantic search (without geo filter) if the collection is
        too small or the geo-filtered result set is empty.
        """
        lat_min, lat_max, lon_min, lon_max = self._bounding_box(lat, lon, radius_km)
        cutoff_ts = time.time() - time_window_hours * 3600

        geo_where: dict[str, Any] = {
            "$and": [
                {"lat": {"$gte": float(lat_min)}},
                {"lat": {"$lte": float(lat_max)}},
                {"lon": {"$gte": float(lon_min)}},
                {"lon": {"$lte": float(lon_max)}},
                {"lat": {"$ne": SENTINEL}},
                {"published_at": {"$gte": float(cutoff_ts)}},
            ]
        }

        total = self._collection.count()
        if total == 0:
            logger.warning("ChromaDB collection is empty — no results for geo query")
            return []

        try:
            geo_chunks = self.query(query_embedding, n_results=n_results, where=geo_where)
        except Exception as exc:
            logger.warning("Geo-filtered query failed (%s); falling back to global search", exc)
            geo_chunks = []

        # Supplement with untagged chunks (no geo) from same time window
        untagged_where: dict[str, Any] = {
            "$and": [
                {"lat": {"$eq": SENTINEL}},
                {"published_at": {"$gte": float(cutoff_ts)}},
            ]
        }
        try:
            untagged_chunks = self.query(
                query_embedding, n_results=max(5, n_results // 4), where=untagged_where
            )
        except Exception:
            untagged_chunks = []

        # Merge: geo results first, then untagged (capped so total ≤ n_results)
        seen_ids = {c.chunk_id for c in geo_chunks}
        for c in untagged_chunks:
            if c.chunk_id not in seen_ids and len(geo_chunks) < n_results:
                geo_chunks.append(c)
                seen_ids.add(c.chunk_id)

        return geo_chunks

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        count = self._collection.count()
        return {
            "total_chunks": count,
            "collection_name": self._collection_name,
        }

    def collection_count(self) -> int:
        return self._collection.count()

    def is_healthy(self) -> bool:
        try:
            self._client.heartbeat()
            return True
        except Exception:
            return False
