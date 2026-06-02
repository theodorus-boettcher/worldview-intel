"""Shared pytest fixtures for worldview-intel test suite."""
from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ingestion.models import Article, Chunk, SourceCitation


# ---------------------------------------------------------------------------
# Sample data fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_article() -> Article:
    return Article(
        url="https://example.com/conflict-news-1",
        title="Clashes reported near eastern border",
        body=(
            "Heavy clashes were reported near the eastern border on Tuesday. "
            "Government forces and armed groups engaged in a fierce battle lasting several hours. "
            "At least 12 casualties were confirmed by local health officials. "
            "The conflict began after a series of incursions last week. "
            "International observers have called for an immediate ceasefire."
        ),
        source="reuters",
        published_at=time.time() - 3600,
        lat=33.5,
        lon=44.4,
        country="IQ",
        themes=["MILITARY", "CRISISLEX_CRISISLEXREC"],
        raw_metadata={"domain": "reuters.com"},
    )


@pytest.fixture
def sample_article_no_geo() -> Article:
    return Article(
        url="https://example.com/conflict-news-2",
        title="Diplomatic talks collapse",
        body="Diplomatic negotiations collapsed after both sides failed to reach agreement.",
        source="bbc",
        published_at=time.time() - 7200,
        lat=None,
        lon=None,
        country="SY",
        themes=["DIPLOMACY"],
        raw_metadata={},
    )


@pytest.fixture
def sample_chunk(sample_article: Article) -> Chunk:
    return Chunk(
        chunk_id="abc123def456",
        article_url=sample_article.url,
        text=(
            "[Source: reuters] [Country: IQ] [Date: 2024-03-15]\n\n"
            "Heavy clashes were reported near the eastern border on Tuesday."
        ),
        source="reuters",
        published_at=sample_article.published_at,
        lat=33.5,
        lon=44.4,
        country="IQ",
        theme="MILITARY",
        chunk_index=0,
        title=sample_article.title,
        embedding=[0.1] * 768,
    )


@pytest.fixture
def sample_chunks(sample_article: Article) -> list[Chunk]:
    chunks = []
    for i in range(3):
        chunks.append(Chunk(
            chunk_id=f"chunk_{i:04d}",
            article_url=sample_article.url,
            text=f"[Source: reuters] [Country: IQ] [Date: 2024-03-15]\n\nChunk {i} text content here.",
            source="reuters",
            published_at=sample_article.published_at,
            lat=33.5,
            lon=44.4,
            country="IQ",
            theme="MILITARY",
            chunk_index=i,
            title=sample_article.title,
            embedding=[0.1 + i * 0.01] * 768,
        ))
    return chunks


# ---------------------------------------------------------------------------
# Mock service fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_chroma_store(sample_chunks) -> MagicMock:
    store = MagicMock()
    store.query_with_geo_filter.return_value = sample_chunks
    store.query.return_value = sample_chunks
    store.collection_count.return_value = len(sample_chunks)
    store.get_stats.return_value = {"total_chunks": len(sample_chunks), "collection_name": "test"}
    store.is_healthy.return_value = True
    store.upsert_chunks.return_value = None
    return store


@pytest.fixture
def mock_embedding_provider() -> MagicMock:
    provider = MagicMock()
    provider.embed_query.return_value = [0.1] * 768
    provider.embed_documents.side_effect = lambda texts: [[0.1] * 768 for _ in texts]
    provider.dimension = 768
    return provider


@pytest.fixture
def mock_llm_provider() -> MagicMock:
    provider = MagicMock()
    provider.generate.return_value = (
        "## Threat Assessment\n"
        "HIGH — Multiple armed clashes reported with significant casualties [1][2].\n\n"
        "## Key Actors\n"
        "- Government forces\n"
        "- Armed opposition groups\n\n"
        "## Geospatial Summary\n"
        "Conflict concentrated in eastern border region.\n\n"
        "## Timeline\n"
        "- 2024-03-15: Clashes begin near border crossing\n\n"
        "## Analysis\n"
        "Escalation indicators present. International observers monitoring.\n\n"
        "## Sources\n"
        "[1] reuters | 2024-03-15 | https://example.com/conflict-news-1\n"
        "[2] bbc | 2024-03-15 | https://example.com/conflict-news-2\n"
    )
    return provider


# ---------------------------------------------------------------------------
# Temporary directory fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    return tmp_path / "data"
