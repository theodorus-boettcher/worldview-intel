"""
APScheduler-based background job that runs the ingest pipeline every N minutes.

Uses AsyncIOScheduler so the job runs on the same event loop as FastAPI.
Exposes last_stats for the /stats endpoint to read without extra I/O.
"""
from __future__ import annotations

import logging

from apscheduler.executors.asyncio import AsyncIOExecutor
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from ingestion.models import IngestStats
from processing.pipeline import IngestPipeline

logger = logging.getLogger(__name__)


class IngestScheduler:
    def __init__(self, pipeline: IngestPipeline, interval_minutes: int = 15) -> None:
        self._pipeline = pipeline
        self._interval = interval_minutes
        self.last_stats: IngestStats | None = None
        self._scheduler = self._build_scheduler()

    def _build_scheduler(self) -> AsyncIOScheduler:
        scheduler = AsyncIOScheduler(
            executors={"default": AsyncIOExecutor()},
            job_defaults={"coalesce": True, "max_instances": 1},
        )
        scheduler.add_job(
            self._run_job,
            trigger="interval",
            minutes=self._interval,
            id="ingest_job",
            name="WorldView Intel Ingestion",
            replace_existing=True,
        )
        return scheduler

    async def _run_job(self) -> None:
        logger.info("Scheduled ingest job firing")
        try:
            stats = await self._pipeline.run()
            self.last_stats = stats
        except Exception as exc:
            logger.error("Scheduled ingest job failed: %s", exc, exc_info=True)

    def start(self) -> None:
        if not self._scheduler.running:
            self._scheduler.start()
            logger.info(
                "IngestScheduler started (interval=%d min)", self._interval
            )

    def stop(self) -> None:
        if self._scheduler.running:
            self._scheduler.shutdown(wait=False)
            logger.info("IngestScheduler stopped")

    @property
    def is_running(self) -> bool:
        return self._scheduler.running

    async def run_once(self) -> IngestStats:
        """Trigger an immediate run outside the schedule (e.g., /ingest/trigger)."""
        stats = await self._pipeline.run()
        self.last_stats = stats
        return stats
