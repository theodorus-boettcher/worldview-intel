"""
IntelRetriever: geo + time + semantic retrieval from ChromaDB.

Queries ChromaDB with a bounding-box + time-window pre-filter, then
deduplicates near-identical chunks from the same article.
"""
from __future__ import annotations

import logging

from embeddings.base import EmbeddingProvider
from ingestion.models import Chunk
from store.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


class IntelRetriever:
    def __init__(self, store: ChromaStore, embedder: EmbeddingProvider) -> None:
        self._store = store
        self._embedder = embedder

    def retrieve(
        self,
        query: str,
        lat: float,
        lon: float,
        radius_km: float,
        time_window_hours: float,
        n_results: int = 20,
    ) -> list[Chunk]:
        query_embedding = self._embedder.embed_query(query)
        chunks = self._store.query_with_geo_filter(
            query_embedding=query_embedding,
            lat=lat,
            lon=lon,
            radius_km=radius_km,
            time_window_hours=time_window_hours,
            n_results=n_results,
        )
        chunks = self._deduplicate_chunks(chunks)
        logger.debug("Retrieved %d chunks for query at (%.3f, %.3f) r=%.0fkm", len(chunks), lat, lon, radius_km)
        return chunks

    def _deduplicate_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        """Keep at most the first 2 chunks per article to avoid context flooding."""
        article_count: dict[str, int] = {}
        deduped: list[Chunk] = []
        for c in chunks:
            count = article_count.get(c.article_url, 0)
            if count < 2:
                deduped.append(c)
                article_count[c.article_url] = count + 1
        return deduped
