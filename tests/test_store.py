"""Tests for storage layer: ChromaStore and IngestTracker."""
from __future__ import annotations

import math
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from store.chroma_store import ChromaStore, SENTINEL


class TestBoundingBox:
    def test_bounding_box_basic(self) -> None:
        lat, lon, radius_km = 48.5, 35.0, 100.0
        lat_min, lat_max, lon_min, lon_max = ChromaStore._bounding_box(lat, lon, radius_km)

        delta_lat = radius_km / 111.0
        delta_lon = radius_km / (111.0 * math.cos(math.radians(lat)))

        assert lat_min == pytest.approx(lat - delta_lat, rel=1e-4)
        assert lat_max == pytest.approx(lat + delta_lat, rel=1e-4)
        assert lon_min == pytest.approx(lon - delta_lon, rel=1e-4)
        assert lon_max == pytest.approx(lon + delta_lon, rel=1e-4)

    def test_bounding_box_symmetric(self) -> None:
        lat_min, lat_max, lon_min, lon_max = ChromaStore._bounding_box(0.0, 0.0, 100.0)
        assert lat_min == pytest.approx(-lat_max, rel=1e-4)
        assert lon_min == pytest.approx(-lon_max, rel=1e-4)

    def test_bounding_box_larger_radius_gives_wider_box(self) -> None:
        box_small = ChromaStore._bounding_box(40.0, 30.0, 50.0)
        box_large = ChromaStore._bounding_box(40.0, 30.0, 200.0)
        # lat_min should be smaller (further south) for larger radius
        assert box_large[0] < box_small[0]
        assert box_large[1] > box_small[1]


class TestChromaWhereClause:
    def test_geo_query_builds_and_clause(self) -> None:
        """Verify that query_with_geo_filter constructs a valid $and where clause."""
        mock_collection = MagicMock()
        mock_collection.count.return_value = 100
        mock_collection.query.return_value = {
            "ids": [[]], "documents": [[]], "metadatas": [[]]
        }

        with patch("chromadb.HttpClient") as mock_client:
            mock_client.return_value.get_or_create_collection.return_value = mock_collection
            store = ChromaStore("localhost", 8000, "test")

        store._collection = mock_collection
        store.query_with_geo_filter(
            query_embedding=[0.1] * 768,
            lat=33.5,
            lon=44.4,
            radius_km=100.0,
            time_window_hours=24.0,
            n_results=10,
        )

        call_kwargs = mock_collection.query.call_args_list[0].kwargs
        where = call_kwargs.get("where") or call_kwargs.get("where", {})
        # Should have $and clause
        assert "$and" in where
        conditions = where["$and"]
        keys = [list(c.keys())[0] for c in conditions]
        assert "lat" in keys
        assert "lon" in keys
        assert "published_at" in keys

    def test_sentinel_excluded_in_geo_filter(self) -> None:
        """The $and clause must exclude sentinel -999.0 lat values."""
        mock_collection = MagicMock()
        mock_collection.count.return_value = 100
        mock_collection.query.return_value = {
            "ids": [[]], "documents": [[]], "metadatas": [[]]
        }

        with patch("chromadb.HttpClient") as mock_client:
            mock_client.return_value.get_or_create_collection.return_value = mock_collection
            store = ChromaStore("localhost", 8000, "test")

        store._collection = mock_collection
        store.query_with_geo_filter(
            query_embedding=[0.1] * 768,
            lat=33.5,
            lon=44.4,
            radius_km=100.0,
            time_window_hours=24.0,
        )

        call_kwargs = mock_collection.query.call_args_list[0].kwargs
        where = call_kwargs.get("where", {})
        conditions = where.get("$and", [])
        # Find the lat != SENTINEL condition
        ne_conditions = [
            c for c in conditions
            if "lat" in c and "$ne" in c.get("lat", {})
        ]
        assert len(ne_conditions) >= 1
        assert ne_conditions[0]["lat"]["$ne"] == SENTINEL


class TestChromaStoreMetadata:
    def test_chunk_to_metadata_sentinel_for_none(self) -> None:
        from ingestion.models import Chunk

        chunk = Chunk(
            chunk_id="test123",
            article_url="https://example.com/test",
            text="Test text",
            source="reuters",
            published_at=time.time(),
            lat=None,
            lon=None,
            country=None,
            theme="MILITARY",
            chunk_index=0,
        )

        with patch("chromadb.HttpClient"):
            store = ChromaStore.__new__(ChromaStore)
            store._collection_name = "test"

        meta = store._chunk_to_metadata(chunk)
        assert meta["lat"] == SENTINEL
        assert meta["lon"] == SENTINEL

    def test_chunk_to_metadata_preserves_real_coords(self) -> None:
        from ingestion.models import Chunk

        chunk = Chunk(
            chunk_id="test456",
            article_url="https://example.com/test",
            text="Test text",
            source="reuters",
            published_at=time.time(),
            lat=33.5,
            lon=44.4,
            country="IQ",
            theme="MILITARY",
            chunk_index=0,
        )

        with patch("chromadb.HttpClient"):
            store = ChromaStore.__new__(ChromaStore)
            store._collection_name = "test"

        meta = store._chunk_to_metadata(chunk)
        assert meta["lat"] == pytest.approx(33.5)
        assert meta["lon"] == pytest.approx(44.4)
        assert meta["country"] == "IQ"


class TestIngestTracker:
    def test_start_and_complete_run(self, tmp_data_dir: Path) -> None:
        from store.ingest_tracker import IngestTracker
        tracker = IngestTracker(tmp_data_dir / "tracker.db")
        run_id = tracker.start_run()
        assert run_id is not None
        tracker.complete_run(run_id, articles=50, chunks=200)
        last = tracker.get_last_run()
        assert last is not None
        assert last["articles_fetched"] == 50
        assert last["chunks_stored"] == 200

    def test_increment_source_count(self, tmp_data_dir: Path) -> None:
        from store.ingest_tracker import IngestTracker
        tracker = IngestTracker(tmp_data_dir / "tracker.db")
        tracker.increment_source_count("reuters", 30)
        tracker.increment_source_count("reuters", 20)
        tracker.increment_source_count("gdelt_doc", 100)
        counts = tracker.get_source_counts()
        assert counts["reuters"] == 50
        assert counts["gdelt_doc"] == 100

    def test_get_last_run_returns_none_when_empty(self, tmp_data_dir: Path) -> None:
        from store.ingest_tracker import IngestTracker
        tracker = IngestTracker(tmp_data_dir / "tracker.db")
        assert tracker.get_last_run() is None

    def test_build_stats(self, tmp_data_dir: Path) -> None:
        from store.ingest_tracker import IngestTracker
        tracker = IngestTracker(tmp_data_dir / "tracker.db")
        tracker.increment_source_count("reuters", 10)
        tracker.increment_source_count("bbc", 5)
        stats = tracker.build_stats(total_chunks=150)
        assert stats.total_chunks == 150
        assert stats.sources_breakdown["reuters"] == 10
        assert stats.sources_breakdown["bbc"] == 5
