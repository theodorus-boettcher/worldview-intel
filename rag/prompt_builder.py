"""
Constructs the OSINT-style system and user prompts from retrieved chunks.

Each chunk is numbered [1], [2], ... for citation tracing in the sitrep.
"""
from __future__ import annotations

import datetime

from ingestion.models import Chunk

SYSTEM_PROMPT = """\
You are a professional OSINT (Open Source Intelligence) analyst. \
Your task is to produce structured, factual situation reports based solely on the provided source excerpts. \
Rules:
- Cite every factual claim with its source number [1], [2], etc.
- Never speculate beyond what the sources directly support.
- Assess threat levels as: LOW / MEDIUM / HIGH / CRITICAL — based strictly on evidence in the sources.
- Be concise and direct. Avoid filler.

Produce your report in this exact markdown structure:

## Threat Assessment
[One sentence threat level determination with justification and citations]

## Key Actors
[Bullet list of state/non-state actors mentioned, with roles]

## Geospatial Summary
[Where events are concentrated, movement patterns, territorial control]

## Timeline
[Chronological summary of key events from the sources]

## Analysis
[Operational implications, escalation indicators, gaps in available intelligence]

## Sources
[Numbered list: [N] Source | Date | URL]
"""


class PromptBuilder:
    def build(
        self,
        query: str,
        chunks: list[Chunk],
        lat: float,
        lon: float,
        radius_km: float,
        time_window_hours: float,
    ) -> tuple[str, str]:
        """Return (system_prompt, user_prompt)."""
        context = self._format_context(chunks)
        area_desc = f"({lat:.3f}°N, {lon:.3f}°E, radius {radius_km:.0f}km)"
        time_desc = f"last {time_window_hours:.0f} hours"

        user_prompt = (
            f"QUERY: {query}\n"
            f"AREA OF INTEREST: {area_desc}\n"
            f"TIME WINDOW: {time_desc}\n\n"
            f"SOURCE EXCERPTS ({len(chunks)} chunks):\n\n"
            f"{context}\n\n"
            "Produce a structured situation report based on the above sources."
        )
        return SYSTEM_PROMPT, user_prompt

    def _format_context(self, chunks: list[Chunk]) -> str:
        lines: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            date_str = datetime.datetime.utcfromtimestamp(chunk.published_at).strftime("%Y-%m-%d %H:%M UTC")
            geo_str = ""
            if chunk.lat is not None and chunk.lon is not None:
                geo_str = f" | Location: {chunk.lat:.3f},{chunk.lon:.3f}"
            country_str = f" | Country: {chunk.country}" if chunk.country else ""
            header = f"[{i}] Source: {chunk.source} | Date: {date_str}{country_str}{geo_str}"
            if chunk.title:
                header += f" | Title: {chunk.title}"
            lines.append(header)
            # Strip the context prefix we added during chunking (already captured above)
            text = chunk.text
            if "\n\n" in text:
                text = text.split("\n\n", 1)[1]
            lines.append(f"Text: {text.strip()}")
            lines.append("")
        return "\n".join(lines)
