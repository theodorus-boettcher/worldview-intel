"""Tests for FastAPI layer using TestClient with mocked dependencies."""
from __future__ import annotations

import time
from unittest.mock import MagicMock, AsyncMock

import pytest
from fastapi.testclient import TestClient

from ingestion.models import IngestStats, SitRep, SourceCitation
from api.schemas import SitRepResponse


def _make_mock_sitrep() -> SitRep:
    return SitRep(
        query="Military activity near border",
        lat=33.5,
        lon=44.4,
        radius_km=100.0,
        time_window_hours=24.0,
        generated_at=time.time(),
        report_markdown=(
            "## Threat Assessment\nHIGH — confirmed clashes [1].\n\n"
            "## Key Actors\n- Government forces\n\n"
            "## Sources\n[1] reuters | 2024-03-15\n"
        ),
        threat_level="HIGH",
        key_actors=["Government forces"],
        source_citations=[
            SourceCitation(
                index=1,
                url="https://example.com/article-1",
                title="Clashes reported",
                source="reuters",
                published_at=time.time() - 3600,
                lat=33.5,
                lon=44.4,
            )
        ],
        chunk_count=5,
    )


def _build_test_app(mock_generator=None, mock_store=None, mock_tracker=None, mock_scheduler=None):
    """Build a FastAPI app with all dependencies replaced by mocks."""
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from api.routes import router

    app = FastAPI()
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.include_router(router)

    # Inject mocks into app.state
    if mock_generator is None:
        mock_generator = MagicMock()
        mock_generator.generate.return_value = _make_mock_sitrep()

    if mock_store is None:
        mock_store = MagicMock()
        mock_store.is_healthy.return_value = True
        mock_store.collection_count.return_value = 150
        mock_store.get_stats.return_value = {"total_chunks": 150, "collection_name": "test"}
        mock_store._collection = MagicMock()
        mock_store._collection.get.return_value = {"metadatas": []}

    if mock_tracker is None:
        mock_tracker = MagicMock()
        mock_tracker.build_stats.return_value = IngestStats(
            total_chunks=150,
            total_articles=30,
            last_ingest_at=time.time() - 900,
            sources_breakdown={"reuters": 15, "gdelt_doc": 10, "bbc": 5},
        )

    if mock_scheduler is None:
        mock_scheduler = MagicMock()
        mock_scheduler.is_running = True

    mock_pipeline = MagicMock()
    mock_pipeline._run_lock = MagicMock()
    mock_pipeline._run_lock.locked.return_value = False

    mock_llm = MagicMock()
    mock_llm.is_available.return_value = True

    from config.config import AppConfig, DeploymentMode
    mock_config = MagicMock(spec=AppConfig)
    mock_config.deployment_mode = DeploymentMode.LOCAL

    app.state.sitrep_generator = mock_generator
    app.state.store = mock_store
    app.state.tracker = mock_tracker
    app.state.scheduler = mock_scheduler
    app.state.pipeline = mock_pipeline
    app.state.llm = mock_llm
    app.state.config = mock_config

    return app


class TestAnalyzeEndpoint:
    def test_analyze_happy_path(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.post("/analyze", json={
            "query": "Military movements near eastern border",
            "lat": 33.5,
            "lon": 44.4,
            "radius_km": 100,
            "time_window_hours": 24,
        })
        assert response.status_code == 200
        data = response.json()
        assert data["threat_level"] == "HIGH"
        assert "report_markdown" in data
        assert data["chunk_count"] == 5
        assert len(data["source_citations"]) == 1
        assert data["source_citations"][0]["source"] == "reuters"

    def test_analyze_validates_lat_out_of_range(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.post("/analyze", json={
            "query": "test",
            "lat": 200.0,   # Invalid: > 90
            "lon": 0.0,
        })
        assert response.status_code == 422

    def test_analyze_validates_lon_out_of_range(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.post("/analyze", json={
            "query": "test",
            "lat": 0.0,
            "lon": -200.0,  # Invalid: < -180
        })
        assert response.status_code == 422

    def test_analyze_validates_negative_radius(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.post("/analyze", json={
            "query": "test",
            "lat": 33.5,
            "lon": 44.4,
            "radius_km": -10,   # Invalid: ≤ 0
        })
        assert response.status_code == 422

    def test_analyze_uses_default_radius_and_time_window(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.post("/analyze", json={
            "query": "test",
            "lat": 33.5,
            "lon": 44.4,
        })
        assert response.status_code == 200
        data = response.json()
        assert data["radius_km"] == 100.0
        assert data["time_window_hours"] == 24.0

    def test_analyze_query_too_short_returns_422(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.post("/analyze", json={
            "query": "ab",   # < 3 chars
            "lat": 33.5,
            "lon": 44.4,
        })
        assert response.status_code == 422


class TestHealthEndpoint:
    def test_health_ok(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["chroma_connected"] is True
        assert data["scheduler_running"] is True
        assert data["collection_count"] == 150

    def test_health_degraded_when_chroma_down(self) -> None:
        mock_store = MagicMock()
        mock_store.is_healthy.return_value = False
        mock_store.collection_count.return_value = 0
        mock_store.get_stats.return_value = {"total_chunks": 0}
        mock_store._collection = MagicMock()
        mock_store._collection.get.return_value = {"metadatas": []}
        app = _build_test_app(mock_store=mock_store)
        client = TestClient(app)
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "degraded"
        assert data["chroma_connected"] is False


class TestStatsEndpoint:
    def test_stats_returns_breakdown(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert data["total_chunks"] == 150
        assert data["total_articles"] == 30
        assert data["sources_breakdown"]["reuters"] == 15


class TestIngestTriggerEndpoint:
    def test_trigger_returns_started(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.post("/ingest/trigger")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "started"

    def test_trigger_returns_skipped_when_locked(self) -> None:
        mock_pipeline = MagicMock()
        mock_pipeline._run_lock = MagicMock()
        mock_pipeline._run_lock.locked.return_value = True

        app = _build_test_app()
        app.state.pipeline = mock_pipeline
        client = TestClient(app)
        response = client.post("/ingest/trigger")
        assert response.status_code == 200
        assert response.json()["status"] == "skipped"


class TestWorldViewLayerEndpoint:
    def test_layer_returns_geojson_structure(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.get("/worldview/layer?hours=6")
        assert response.status_code == 200
        data = response.json()
        assert data["type"] == "FeatureCollection"
        assert "features" in data
        assert isinstance(data["features"], list)
        assert "generated_at" in data
        assert "event_count" in data

    def test_layer_accepts_bbox_params(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.get(
            "/worldview/layer?hours=24&min_lat=30&max_lat=40&min_lon=40&max_lon=50"
        )
        assert response.status_code == 200

    def test_layer_rejects_invalid_hours(self) -> None:
        app = _build_test_app()
        client = TestClient(app)
        response = client.get("/worldview/layer?hours=0")
        assert response.status_code == 422
