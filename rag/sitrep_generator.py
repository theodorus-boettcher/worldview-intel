"""
SitRepGenerator: orchestrates retrieve → prompt → LLM → parse → SitRep.
"""
from __future__ import annotations

import logging
import re
import time

from ingestion.models import Chunk, SitRep, SourceCitation
from llm.base import LLMProvider
from rag.prompt_builder import PromptBuilder
from rag.retriever import IntelRetriever

logger = logging.getLogger(__name__)

_THREAT_LEVELS = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
_THREAT_RE = re.compile(r"\b(CRITICAL|HIGH|MEDIUM|LOW)\b", re.IGNORECASE)
_ACTOR_RE = re.compile(r"^[-*•]\s+(.+)$", re.MULTILINE)
_SECTION_RE = re.compile(r"^##\s+(.+)$", re.MULTILINE)


class SitRepGenerator:
    def __init__(
        self,
        retriever: IntelRetriever,
        prompt_builder: PromptBuilder,
        llm: LLMProvider,
        n_chunks: int = 20,
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> None:
        self._retriever = retriever
        self._prompt_builder = prompt_builder
        self._llm = llm
        self._n_chunks = n_chunks
        self._max_tokens = max_tokens
        self._temperature = temperature

    def generate(
        self,
        query: str,
        lat: float,
        lon: float,
        radius_km: float,
        time_window_hours: float,
    ) -> SitRep:
        t0 = time.time()
        chunks = self._retriever.retrieve(query, lat, lon, radius_km, time_window_hours, self._n_chunks)

        if not chunks:
            logger.warning("No chunks retrieved for query at (%.3f, %.3f)", lat, lon)
            return SitRep(
                query=query, lat=lat, lon=lon, radius_km=radius_km,
                time_window_hours=time_window_hours, generated_at=time.time(),
                report_markdown=(
                    "## Threat Assessment\nUNKNOWN — No relevant intelligence found in the current "
                    "time window and area of interest. The vector store may be empty or no sources "
                    "match this region."
                ),
                threat_level="UNKNOWN",
                key_actors=[],
                source_citations=[],
                chunk_count=0,
            )

        system_prompt, user_prompt = self._prompt_builder.build(
            query=query, chunks=chunks, lat=lat, lon=lon,
            radius_km=radius_km, time_window_hours=time_window_hours,
        )

        logger.debug("Calling LLM with %d chunks as context", len(chunks))
        try:
            markdown = self._llm.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                max_tokens=self._max_tokens,
                temperature=self._temperature,
            )
        except Exception as exc:
            logger.error("LLM generation failed: %s", exc)
            markdown = f"## Threat Assessment\nUNKNOWN — LLM generation failed: {exc}"

        elapsed = time.time() - t0
        logger.info("SitRep generated in %.1fs (chunks=%d)", elapsed, len(chunks))

        return SitRep(
            query=query,
            lat=lat,
            lon=lon,
            radius_km=radius_km,
            time_window_hours=time_window_hours,
            generated_at=time.time(),
            report_markdown=markdown,
            threat_level=self._parse_threat_level(markdown),
            key_actors=self._parse_key_actors(markdown),
            source_citations=self._build_citations(chunks),
            chunk_count=len(chunks),
        )

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------

    def _parse_threat_level(self, markdown: str) -> str:
        # Look inside the ## Threat Assessment section first
        section = _extract_section(markdown, "Threat Assessment")
        text = section if section else markdown
        match = _THREAT_RE.search(text)
        if match:
            return match.group(1).upper()
        return "UNKNOWN"

    def _parse_key_actors(self, markdown: str) -> list[str]:
        section = _extract_section(markdown, "Key Actors") or ""
        actors: list[str] = []
        for match in _ACTOR_RE.finditer(section):
            actor = match.group(1).strip()
            if actor and len(actor) < 150:
                actors.append(actor)
        return actors[:20]   # cap at 20

    def _build_citations(self, chunks: list[Chunk]) -> list[SourceCitation]:
        seen_urls: dict[str, SourceCitation] = {}
        idx = 1
        for chunk in chunks:
            if chunk.article_url not in seen_urls:
                seen_urls[chunk.article_url] = SourceCitation(
                    index=idx,
                    url=chunk.article_url,
                    title=chunk.title or chunk.article_url,
                    source=chunk.source,
                    published_at=chunk.published_at,
                    lat=chunk.lat,
                    lon=chunk.lon,
                )
                idx += 1
        return list(seen_urls.values())


def _extract_section(markdown: str, section_name: str) -> str | None:
    """Extract text between ## section_name and the next ## heading."""
    pattern = re.compile(
        rf"##\s+{re.escape(section_name)}\s*\n(.*?)(?=\n##\s|\Z)",
        re.IGNORECASE | re.DOTALL,
    )
    match = pattern.search(markdown)
    return match.group(1).strip() if match else None
