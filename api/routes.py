"""
FastAPI route handlers for worldview-intel.

All LLM/embedding calls are sync; they run in a thread pool via
asyncio.run_in_executor so they don't block the event loop.
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import asdict
from functools import partial

from fastapi import APIRouter, HTTPException, Query, Request

from api.schemas import (
    AnalyzeRequest,
    HealthResponse,
    IngestTriggerResponse,
    SitRepResponse,
    SourceCitationResponse,
    StatsResponse,
    WorldViewLayerResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_services(request: Request):
    return request.app.state


# ---------------------------------------------------------------------------
# /analyze
# ---------------------------------------------------------------------------

@router.post("/analyze", response_model=SitRepResponse, tags=["Intel"])
async def analyze(req: AnalyzeRequest, request: Request) -> SitRepResponse:
    """
    Generate an OSINT situation report for a geographic area and query.

    Retrieves relevant intelligence chunks from ChromaDB using a bounding-box +
    time-window pre-filter and semantic similarity, then passes them to an
    abliterated LLM to generate a structured markdown sitrep.
    """
    svc = _get_services(request)
    generator = svc.sitrep_generator
    loop = asyncio.get_running_loop()

    fn = partial(
        generator.generate,
        req.query, req.lat, req.lon, req.radius_km, req.time_window_hours,
    )
    try:
        sitrep = await loop.run_in_executor(None, fn)
    except Exception as exc:
        logger.error("SitRep generation error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}")

    citations = [
        SourceCitationResponse(
            index=c.index, url=c.url, title=c.title, source=c.source,
            published_at=c.published_at, lat=c.lat, lon=c.lon,
        )
        for c in sitrep.source_citations
    ]
    return SitRepResponse(
        query=sitrep.query,
        lat=sitrep.lat,
        lon=sitrep.lon,
        radius_km=sitrep.radius_km,
        time_window_hours=sitrep.time_window_hours,
        generated_at=sitrep.generated_at,
        report_markdown=sitrep.report_markdown,
        threat_level=sitrep.threat_level,
        key_actors=sitrep.key_actors,
        source_citations=citations,
        chunk_count=sitrep.chunk_count,
    )


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health(request: Request) -> HealthResponse:
    svc = _get_services(request)

    chroma_ok = False
    collection_count = 0
    try:
        chroma_ok = svc.store.is_healthy()
        collection_count = svc.store.collection_count()
    except Exception:
        pass

    llm_ok = False
    try:
        if hasattr(svc.llm, "is_available"):
            llm_ok = svc.llm.is_available()
        else:
            llm_ok = True   # transformers provider — assume loaded
    except Exception:
        pass

    scheduler_ok = svc.scheduler.is_running

    status = "ok" if (chroma_ok and llm_ok and scheduler_ok) else "degraded"
    return HealthResponse(
        status=status,
        chroma_connected=chroma_ok,
        llm_available=llm_ok,
        scheduler_running=scheduler_ok,
        deployment_mode=svc.config.deployment_mode.value,
        collection_count=collection_count,
    )


# ---------------------------------------------------------------------------
# /stats
# ---------------------------------------------------------------------------

@router.get("/stats", response_model=StatsResponse, tags=["System"])
async def stats(request: Request) -> StatsResponse:
    svc = _get_services(request)
    chroma_stats = svc.store.get_stats()
    ingest_stats = svc.tracker.build_stats(chroma_stats["total_chunks"])
    return StatsResponse(
        total_chunks=ingest_stats.total_chunks,
        total_articles=ingest_stats.total_articles,
        last_ingest_at=ingest_stats.last_ingest_at,
        sources_breakdown=ingest_stats.sources_breakdown,
        geographic_coverage=ingest_stats.geographic_coverage,
    )


# ---------------------------------------------------------------------------
# /ingest/trigger
# ---------------------------------------------------------------------------

@router.post("/ingest/trigger", response_model=IngestTriggerResponse, tags=["System"])
async def trigger_ingest(request: Request) -> IngestTriggerResponse:
    """Manually kick off an ingest cycle. Non-blocking if already running."""
    svc = _get_services(request)
    if svc.pipeline._run_lock.locked():
        return IngestTriggerResponse(
            status="skipped",
            message="An ingest cycle is already in progress.",
        )
    # Fire and forget — don't await, return immediately
    asyncio.create_task(svc.scheduler.run_once())
    return IngestTriggerResponse(
        status="started",
        message="Ingest cycle triggered. Check /stats for progress.",
    )


# ---------------------------------------------------------------------------
# /worldview/layer  — GeoJSON layer for map overlay
# ---------------------------------------------------------------------------

@router.get("/worldview/layer", response_model=WorldViewLayerResponse, tags=["WorldView"])
async def worldview_layer(
    request: Request,
    hours: float = Query(default=6.0, gt=0, le=72, description="Look-back window in hours"),
    min_lat: float | None = Query(default=None, ge=-90, le=90),
    max_lat: float | None = Query(default=None, ge=-90, le=90),
    min_lon: float | None = Query(default=None, ge=-180, le=180),
    max_lon: float | None = Query(default=None, ge=-180, le=180),
) -> WorldViewLayerResponse:
    """
    Returns a GeoJSON FeatureCollection of recent geo-tagged events.

    Events are grid-clustered (~11km cells) to keep the payload lightweight.
    Suitable for direct use as a Mapbox/MapLibre data source.
    """
    svc = _get_services(request)
    cutoff = time.time() - hours * 3600

    # Build the ChromaDB where filter
    from store.chroma_store import SENTINEL
    where_clauses: list[dict] = [
        {"lat": {"$ne": SENTINEL}},
        {"published_at": {"$gte": cutoff}},
    ]
    if min_lat is not None:
        where_clauses.append({"lat": {"$gte": float(min_lat)}})
    if max_lat is not None:
        where_clauses.append({"lat": {"$lte": float(max_lat)}})
    if min_lon is not None:
        where_clauses.append({"lon": {"$gte": float(min_lon)}})
    if max_lon is not None:
        where_clauses.append({"lon": {"$lte": float(max_lon)}})

    where = {"$and": where_clauses} if len(where_clauses) > 1 else where_clauses[0]

    # Retrieve raw chunks (no semantic query — just metadata scan)
    try:
        from chromadb.api.types import IncludeEnum
        raw = svc.store._collection.get(
            where=where,
            include=["metadatas", "documents"],
            limit=2000,
        )
        metas = raw.get("metadatas") or []
    except Exception as exc:
        logger.warning("worldview/layer query failed: %s", exc)
        metas = []

    # Grid-cluster: round lat/lon to 1 decimal (~11km cells)
    cells: dict[tuple[float, float], dict] = {}
    for meta in metas:
        lat = meta.get("lat")
        lon = meta.get("lon")
        if lat is None or lon is None or lat == SENTINEL:
            continue
        cell_key = (round(float(lat), 1), round(float(lon), 1))
        if cell_key not in cells:
            cells[cell_key] = {
                "lat": cell_key[0],
                "lon": cell_key[1],
                "chunk_count": 0,
                "sources": set(),
                "themes": set(),
                "max_pub_at": 0.0,
                "title": meta.get("title", ""),
                "url": meta.get("article_url", ""),
            }
        cell = cells[cell_key]
        cell["chunk_count"] += 1
        cell["sources"].add(meta.get("source", ""))
        cell["themes"].add(meta.get("theme", ""))
        pub = float(meta.get("published_at", 0))
        if pub > cell["max_pub_at"]:
            cell["max_pub_at"] = pub
            cell["title"] = meta.get("title", "")
            cell["url"] = meta.get("article_url", "")

    features = []
    for cell in cells.values():
        count = cell["chunk_count"]
        threat = _count_to_threat(count)
        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [cell["lon"], cell["lat"]],
            },
            "properties": {
                "chunk_count": count,
                "sources": list(cell["sources"]),
                "theme": ", ".join(cell["themes"]),
                "published_at": cell["max_pub_at"],
                "title": cell["title"],
                "url": cell["url"],
                "threat_indicator": threat,
            },
        })

    return WorldViewLayerResponse(
        features=features,
        generated_at=time.time(),
        event_count=len(features),
    )


def _count_to_threat(chunk_count: int) -> str:
    """Simple heuristic: more co-located chunks ≈ higher activity level."""
    if chunk_count >= 20:
        return "CRITICAL"
    if chunk_count >= 10:
        return "HIGH"
    if chunk_count >= 4:
        return "MEDIUM"
    return "LOW"
