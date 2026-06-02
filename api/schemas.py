"""Pydantic request/response models for the FastAPI layer."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000, description="Intelligence query")
    lat: float = Field(..., ge=-90, le=90, description="Center latitude")
    lon: float = Field(..., ge=-180, le=180, description="Center longitude")
    radius_km: float = Field(default=100.0, gt=0, le=5000, description="Search radius in km")
    time_window_hours: float = Field(default=24.0, gt=0, le=168, description="Look-back window in hours")

    model_config = {"json_schema_extra": {
        "example": {
            "query": "Military movements and conflict in eastern Ukraine",
            "lat": 48.5,
            "lon": 35.0,
            "radius_km": 200,
            "time_window_hours": 24,
        }
    }}


class SourceCitationResponse(BaseModel):
    index: int
    url: str
    title: str
    source: str
    published_at: float
    lat: float | None = None
    lon: float | None = None


class SitRepResponse(BaseModel):
    query: str
    lat: float
    lon: float
    radius_km: float
    time_window_hours: float
    generated_at: float
    report_markdown: str
    threat_level: str
    key_actors: list[str]
    source_citations: list[SourceCitationResponse]
    chunk_count: int


class StatsResponse(BaseModel):
    total_chunks: int
    total_articles: int
    last_ingest_at: float | None = None
    sources_breakdown: dict[str, int]
    geographic_coverage: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    chroma_connected: bool
    llm_available: bool
    scheduler_running: bool
    deployment_mode: str
    collection_count: int


class IngestTriggerResponse(BaseModel):
    status: str
    message: str


class WorldViewLayerResponse(BaseModel):
    type: str = "FeatureCollection"
    features: list[dict[str, Any]]
    generated_at: float
    event_count: int
