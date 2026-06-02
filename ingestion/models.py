"""
Core dataclasses shared across all ingestion and processing layers.
These form the contract between every module in worldview-intel.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Article:
    """A single news article or event record from any source."""
    url: str
    title: str
    body: str
    source: str                     # e.g. "reuters", "gdelt_doc", "acled"
    published_at: float             # unix timestamp
    lat: float | None
    lon: float | None
    country: str | None             # ISO-2 or full name
    themes: list[str] = field(default_factory=list)
    raw_metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    """A sub-article text chunk ready for embedding and storage."""
    chunk_id: str                   # sha256(url::chunk_index)[:16]
    article_url: str
    text: str                       # includes context prefix
    source: str
    published_at: float
    lat: float | None               # -999.0 sentinel when unknown
    lon: float | None               # -999.0 sentinel when unknown
    country: str | None
    theme: str                      # primary / comma-joined themes
    chunk_index: int
    title: str = ""
    embedding: list[float] | None = None


@dataclass
class SourceCitation:
    """A numbered source reference included in a SitRep."""
    index: int
    url: str
    title: str
    source: str
    published_at: float
    lat: float | None
    lon: float | None


@dataclass
class SitRep:
    """A structured situation report produced by the RAG stack."""
    query: str
    lat: float
    lon: float
    radius_km: float
    time_window_hours: float
    generated_at: float
    report_markdown: str
    threat_level: str               # LOW / MEDIUM / HIGH / CRITICAL / UNKNOWN
    key_actors: list[str]
    source_citations: list[SourceCitation]
    chunk_count: int


@dataclass
class IngestStats:
    """Statistics from one or more ingestion runs."""
    total_chunks: int = 0
    total_articles: int = 0
    last_ingest_at: float | None = None
    sources_breakdown: dict[str, int] = field(default_factory=dict)
    geographic_coverage: list[dict] = field(default_factory=list)

    def merge(self, other: "IngestStats") -> "IngestStats":
        """Return a new IngestStats combining self and other (for aggregation)."""
        merged_sources = dict(self.sources_breakdown)
        for src, count in other.sources_breakdown.items():
            merged_sources[src] = merged_sources.get(src, 0) + count
        return IngestStats(
            total_chunks=self.total_chunks + other.total_chunks,
            total_articles=self.total_articles + other.total_articles,
            last_ingest_at=max(
                t for t in [self.last_ingest_at, other.last_ingest_at] if t is not None
            ) if (self.last_ingest_at or other.last_ingest_at) else None,
            sources_breakdown=merged_sources,
            geographic_coverage=self.geographic_coverage or other.geographic_coverage,
        )
