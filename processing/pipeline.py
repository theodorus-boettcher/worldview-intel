"""
IngestPipeline: orchestrates the full ingest cycle.

  fetch_all_sources → deduplicate → chunk → geotag → embed → store

Designed to be called by the APScheduler job and by the /ingest/trigger
endpoint. An asyncio.Lock prevents concurrent runs.
"""
from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

import httpx

from config.config import AppConfig
from embeddings.base import EmbeddingProvider
from ingestion.acled import AcledClient
from ingestion.deduplicator import Deduplicator
from ingestion.gdelt_doc import GdeltDocClient
from ingestion.gdelt_geo import GdeltGeoClient
from ingestion.models import Article, Chunk, IngestStats
from ingestion.rss_feeds import RssFeedClient
from processing.chunker import ArticleChunker
from processing.geotagging import GeoTagger
from store.chroma_store import ChromaStore
from store.ingest_tracker import IngestTracker

logger = logging.getLogger(__name__)

_EMBED_BATCH_SIZE = 64


class IngestPipeline:
    def __init__(
        self,
        config: AppConfig,
        embedder: EmbeddingProvider,
        store: ChromaStore,
        tracker: IngestTracker,
        deduplicator: Deduplicator,
    ) -> None:
        self._config = config
        self._embedder = embedder
        self._store = store
        self._tracker = tracker
        self._dedup = deduplicator
        self._chunker = ArticleChunker()
        self._tagger = GeoTagger()
        self._run_lock = asyncio.Lock()
        self._http_session: httpx.AsyncClient | None = None

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    async def run(self) -> IngestStats:
        """Execute one full ingest cycle. Non-reentrant (skips if already running)."""
        if self._run_lock.locked():
            logger.info("Ingest already in progress; skipping this trigger")
            return IngestStats()

        async with self._run_lock:
            run_id = self._tracker.start_run()
            t0 = time.time()
            logger.info("Ingest cycle started (run_id=%d)", run_id)

            try:
                articles = await self._fetch_all_sources()
                new_articles = self._deduplicate(articles)
                logger.info("After dedup: %d new articles (of %d fetched)", len(new_articles), len(articles))

                chunks = await self._process_articles(new_articles)
                stored = await self._embed_and_store(chunks)

                # Update per-source counts
                source_counts: dict[str, int] = {}
                for a in new_articles:
                    source_counts[a.source] = source_counts.get(a.source, 0) + 1
                for src, count in source_counts.items():
                    self._tracker.increment_source_count(src, count)

                self._tracker.complete_run(run_id, len(new_articles), stored)
                duration = time.time() - t0
                logger.info(
                    "Ingest cycle complete: articles=%d chunks=%d stored=%d duration=%.1fs",
                    len(new_articles), len(chunks), stored, duration,
                )
                return self._tracker.build_stats(self._store.collection_count())

            except Exception as exc:
                logger.error("Ingest cycle failed: %s", exc, exc_info=True)
                self._tracker.complete_run(run_id, 0, 0)
                raise

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------

    async def _fetch_all_sources(self) -> list[Article]:
        cfg = self._config.ingestion
        session = await self._get_session()
        sem = asyncio.Semaphore(cfg.full_text_semaphore_limit)

        gdelt_geo = GdeltGeoClient(session)
        gdelt_doc = GdeltDocClient(session, cfg.gdelt_themes, sem)
        rss = RssFeedClient(cfg.rss_feeds, session, sem)

        tasks = [
            gdelt_geo.fetch_events(),
            gdelt_doc.fetch_articles(maxrecords=min(250, cfg.max_articles_per_run)),
            rss.fetch_all(),
        ]

        if cfg.acled_api_key:
            acled = AcledClient(cfg.acled_api_key, cfg.acled_email, session)
            tasks.append(acled.fetch_recent_events())

        results = await asyncio.gather(*tasks, return_exceptions=True)
        articles: list[Article] = []
        source_names = ["gdelt_geo", "gdelt_doc", "rss"] + (["acled"] if cfg.acled_api_key else [])
        for name, result in zip(source_names, results):
            if isinstance(result, Exception):
                logger.warning("Source '%s' failed: %s", name, result)
            else:
                articles.extend(result)   # type: ignore[arg-type]

        return articles

    def _deduplicate(self, articles: list[Article]) -> list[Article]:
        urls = [a.url for a in articles]
        new_urls = set(self._dedup.filter_new(urls))
        return [a for a in articles if a.url in new_urls]

    async def _process_articles(self, articles: list[Article]) -> list[Chunk]:
        """Chunk and geotag articles. Geotagging runs in a thread executor."""
        all_chunks: list[Chunk] = []
        for article in articles:
            raw_chunks = self._chunker.chunk(article)
            if not raw_chunks:
                continue
            # Geotag
            geo = await asyncio.get_event_loop().run_in_executor(
                None, self._tagger.tag, article
            )
            for c in raw_chunks:
                c.lat = geo.lat
                c.lon = geo.lon
                c.country = geo.country or c.country
            all_chunks.extend(raw_chunks)

        # Safety cap
        cap = self._config.ingestion.max_articles_per_run * 10
        if len(all_chunks) > cap:
            logger.warning("Capping chunks at %d (was %d)", cap, len(all_chunks))
            all_chunks = all_chunks[:cap]

        return all_chunks

    async def _embed_and_store(self, chunks: list[Chunk]) -> int:
        if not chunks:
            return 0

        stored = 0
        for batch_start in range(0, len(chunks), _EMBED_BATCH_SIZE):
            batch = chunks[batch_start: batch_start + _EMBED_BATCH_SIZE]
            texts = [c.text for c in batch]

            try:
                embeddings = await asyncio.get_event_loop().run_in_executor(
                    None, self._embedder.embed_documents, texts
                )
            except Exception as exc:
                logger.error("Embedding batch failed: %s", exc)
                continue

            for chunk, emb in zip(batch, embeddings):
                chunk.embedding = emb

            try:
                self._store.upsert_chunks(batch)
                # Mark URLs as seen only after successful store
                urls = list({c.article_url for c in batch})
                self._dedup.mark_seen_batch(urls)
                stored += len(batch)
            except Exception as exc:
                logger.error("ChromaDB upsert failed: %s", exc)

        return stored

    # ------------------------------------------------------------------
    # HTTP session management
    # ------------------------------------------------------------------

    async def _get_session(self) -> httpx.AsyncClient:
        if self._http_session is None or self._http_session.is_closed:
            self._http_session = httpx.AsyncClient(
                timeout=30,
                follow_redirects=True,
                headers={"User-Agent": "worldview-intel/1.0"},
            )
        return self._http_session

    async def close(self) -> None:
        if self._http_session and not self._http_session.is_closed:
            await self._http_session.aclose()


def build_pipeline(config: AppConfig, embedder: EmbeddingProvider) -> IngestPipeline:
    """Convenience factory used in app.py lifespan."""
    data_dir = Path(config.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    store = ChromaStore(config.chroma.host, config.chroma.port, config.chroma.collection_name)
    tracker = IngestTracker(data_dir / "ingest_tracker.db")
    dedup = Deduplicator(data_dir / "dedup.db")
    dedup.prune_days(config.ingestion.dedupe_ttl_days)

    return IngestPipeline(
        config=config,
        embedder=embedder,
        store=store,
        tracker=tracker,
        deduplicator=dedup,
    )
