"""
FastAPI application factory with lifespan context manager.

Wires together all providers (config, embeddings, LLM, ChromaDB,
pipeline, scheduler) and exposes them via app.state for route handlers.
"""
from __future__ import annotations

import logging
import logging.config
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from config.config import AppConfig, get_config
from embeddings.factory import build_embedding_provider
from ingestion.scheduler import IngestScheduler
from llm.factory import build_llm_provider
from processing.pipeline import IngestPipeline, build_pipeline
from rag.prompt_builder import PromptBuilder
from rag.retriever import IntelRetriever
from rag.sitrep_generator import SitRepGenerator
from store.chroma_store import ChromaStore
from store.ingest_tracker import IngestTracker

logger = logging.getLogger(__name__)


def _configure_logging(log_level: str) -> None:
    logging.config.dictConfig({
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "json": {
                "()": "pythonjsonlogger.jsonlogger.JsonFormatter",
                "format": "%(asctime)s %(levelname)s %(name)s %(message)s",
            },
            "simple": {
                "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "formatter": "simple",
            }
        },
        "root": {
            "level": log_level,
            "handlers": ["console"],
        },
    })


def create_app(config: AppConfig | None = None) -> FastAPI:
    if config is None:
        config = get_config()

    _configure_logging(config.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("WorldView Intel API starting up (mode=%s)", config.deployment_mode.value)

        # Build providers
        embedder = build_embedding_provider(config)
        llm = build_llm_provider(config)

        # Storage
        data_dir = Path(config.data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        store = ChromaStore(config.chroma.host, config.chroma.port, config.chroma.collection_name)
        tracker = IngestTracker(data_dir / "ingest_tracker.db")

        # Pipeline and scheduler
        pipeline: IngestPipeline = build_pipeline(config, embedder)
        scheduler = IngestScheduler(pipeline, config.ingestion.interval_minutes)

        # RAG stack
        retriever = IntelRetriever(store, embedder)
        prompt_builder = PromptBuilder()
        sitrep_generator = SitRepGenerator(retriever, prompt_builder, llm)

        # Attach to app state for route handlers
        app.state.config = config
        app.state.store = store
        app.state.tracker = tracker
        app.state.pipeline = pipeline
        app.state.scheduler = scheduler
        app.state.llm = llm
        app.state.sitrep_generator = sitrep_generator

        scheduler.start()
        logger.info("Startup complete. Scheduler running every %d min.", config.ingestion.interval_minutes)

        yield  # ← application is live here

        # Shutdown
        logger.info("Shutting down WorldView Intel API")
        scheduler.stop()
        await pipeline.close()
        tracker.close()

    app = FastAPI(
        title="WorldView Intel API",
        description=(
            "Geospatial OSINT intelligence layer for WorldView. "
            "Ingests GDELT + RSS + ACLED, stores in ChromaDB, and generates "
            "situation reports via abliterated LLM RAG."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],        # WorldView browser/Electron client
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)

    return app


# Entry point for `uvicorn api.app:app`
app = create_app()
