"""Tests for RAG stack: retriever, prompt builder, sitrep generator."""
from __future__ import annotations

import time
from unittest.mock import MagicMock

import pytest

from ingestion.models import Chunk, SourceCitation
from rag.prompt_builder import PromptBuilder
from rag.sitrep_generator import SitRepGenerator, _extract_section


class TestPromptBuilder:
    def test_builds_numbered_citations(self, sample_chunks: list[Chunk]) -> None:
        builder = PromptBuilder()
        _, user_prompt = builder.build(
            query="Military activity", chunks=sample_chunks,
            lat=33.5, lon=44.4, radius_km=100, time_window_hours=24
        )
        assert "[1]" in user_prompt
        assert "[2]" in user_prompt
        assert "[3]" in user_prompt

    def test_user_prompt_includes_query(self, sample_chunks: list[Chunk]) -> None:
        builder = PromptBuilder()
        _, user_prompt = builder.build(
            query="Conflict escalation analysis", chunks=sample_chunks,
            lat=33.5, lon=44.4, radius_km=100, time_window_hours=24
        )
        assert "Conflict escalation analysis" in user_prompt

    def test_user_prompt_includes_area(self, sample_chunks: list[Chunk]) -> None:
        builder = PromptBuilder()
        _, user_prompt = builder.build(
            query="test", chunks=sample_chunks,
            lat=33.5, lon=44.4, radius_km=200, time_window_hours=12
        )
        assert "200" in user_prompt   # radius
        assert "12" in user_prompt    # time window

    def test_system_prompt_contains_osint_sections(self, sample_chunks: list[Chunk]) -> None:
        builder = PromptBuilder()
        system_prompt, _ = builder.build(
            query="test", chunks=sample_chunks,
            lat=0, lon=0, radius_km=100, time_window_hours=24
        )
        assert "## Threat Assessment" in system_prompt
        assert "## Key Actors" in system_prompt
        assert "## Sources" in system_prompt

    def test_context_includes_source_metadata(self, sample_chunks: list[Chunk]) -> None:
        builder = PromptBuilder()
        _, user_prompt = builder.build(
            query="test", chunks=sample_chunks,
            lat=33.5, lon=44.4, radius_km=100, time_window_hours=24
        )
        assert "reuters" in user_prompt
        assert "IQ" in user_prompt

    def test_empty_chunks_produces_valid_prompt(self) -> None:
        builder = PromptBuilder()
        _, user_prompt = builder.build(
            query="test", chunks=[],
            lat=0, lon=0, radius_km=100, time_window_hours=24
        )
        assert "0 chunks" in user_prompt


class TestSitRepGenerator:
    def test_parses_high_threat_level(
        self,
        mock_chroma_store: MagicMock,
        mock_embedding_provider: MagicMock,
        mock_llm_provider: MagicMock,
        sample_chunks: list[Chunk],
    ) -> None:
        from rag.retriever import IntelRetriever
        mock_chroma_store.query_with_geo_filter.return_value = sample_chunks
        retriever = IntelRetriever(mock_chroma_store, mock_embedding_provider)
        builder = PromptBuilder()
        generator = SitRepGenerator(retriever, builder, mock_llm_provider)

        sitrep = generator.generate("conflict", 33.5, 44.4, 100, 24)
        assert sitrep.threat_level == "HIGH"

    def test_parses_key_actors(
        self,
        mock_chroma_store: MagicMock,
        mock_embedding_provider: MagicMock,
        mock_llm_provider: MagicMock,
        sample_chunks: list[Chunk],
    ) -> None:
        from rag.retriever import IntelRetriever
        retriever = IntelRetriever(mock_chroma_store, mock_embedding_provider)
        generator = SitRepGenerator(retriever, PromptBuilder(), mock_llm_provider)
        sitrep = generator.generate("conflict", 33.5, 44.4, 100, 24)
        assert "Government forces" in sitrep.key_actors
        assert "Armed opposition groups" in sitrep.key_actors

    def test_handles_malformed_llm_output(
        self,
        mock_chroma_store: MagicMock,
        mock_embedding_provider: MagicMock,
        sample_chunks: list[Chunk],
    ) -> None:
        from rag.retriever import IntelRetriever
        mock_llm = MagicMock()
        mock_llm.generate.return_value = "No section structure here — just random text"
        retriever = IntelRetriever(mock_chroma_store, mock_embedding_provider)
        generator = SitRepGenerator(retriever, PromptBuilder(), mock_llm)
        sitrep = generator.generate("conflict", 33.5, 44.4, 100, 24)
        assert sitrep.threat_level == "UNKNOWN"
        assert "random text" in sitrep.report_markdown

    def test_returns_unknown_sitrep_when_no_chunks(
        self,
        mock_embedding_provider: MagicMock,
        mock_llm_provider: MagicMock,
    ) -> None:
        from rag.retriever import IntelRetriever
        empty_store = MagicMock()
        empty_store.query_with_geo_filter.return_value = []
        retriever = IntelRetriever(empty_store, mock_embedding_provider)
        generator = SitRepGenerator(retriever, PromptBuilder(), mock_llm_provider)
        sitrep = generator.generate("conflict", 33.5, 44.4, 100, 24)
        assert sitrep.threat_level == "UNKNOWN"
        assert sitrep.chunk_count == 0
        mock_llm_provider.generate.assert_not_called()

    def test_builds_source_citations(
        self,
        mock_chroma_store: MagicMock,
        mock_embedding_provider: MagicMock,
        mock_llm_provider: MagicMock,
        sample_chunks: list[Chunk],
    ) -> None:
        from rag.retriever import IntelRetriever
        retriever = IntelRetriever(mock_chroma_store, mock_embedding_provider)
        generator = SitRepGenerator(retriever, PromptBuilder(), mock_llm_provider)
        sitrep = generator.generate("conflict", 33.5, 44.4, 100, 24)
        assert len(sitrep.source_citations) >= 1
        assert all(isinstance(c, SourceCitation) for c in sitrep.source_citations)
        assert sitrep.source_citations[0].index == 1

    def test_llm_called_with_system_and_user_prompt(
        self,
        mock_chroma_store: MagicMock,
        mock_embedding_provider: MagicMock,
        mock_llm_provider: MagicMock,
        sample_chunks: list[Chunk],
    ) -> None:
        from rag.retriever import IntelRetriever
        retriever = IntelRetriever(mock_chroma_store, mock_embedding_provider)
        generator = SitRepGenerator(retriever, PromptBuilder(), mock_llm_provider)
        generator.generate("conflict", 33.5, 44.4, 100, 24)
        mock_llm_provider.generate.assert_called_once()
        call_kwargs = mock_llm_provider.generate.call_args
        assert "system_prompt" in call_kwargs.kwargs or len(call_kwargs.args) >= 2


class TestExtractSection:
    def test_extracts_existing_section(self) -> None:
        md = "## Threat Assessment\nHIGH — confirmed\n\n## Key Actors\n- Actor A\n"
        result = _extract_section(md, "Threat Assessment")
        assert result == "HIGH — confirmed"

    def test_returns_none_for_missing_section(self) -> None:
        md = "## Key Actors\n- Actor A\n"
        result = _extract_section(md, "Threat Assessment")
        assert result is None


class TestIntelRetriever:
    def test_calls_store_with_correct_params(
        self,
        mock_chroma_store: MagicMock,
        mock_embedding_provider: MagicMock,
    ) -> None:
        from rag.retriever import IntelRetriever
        retriever = IntelRetriever(mock_chroma_store, mock_embedding_provider)
        retriever.retrieve("conflict", lat=33.5, lon=44.4, radius_km=150, time_window_hours=12)

        mock_chroma_store.query_with_geo_filter.assert_called_once_with(
            query_embedding=mock_embedding_provider.embed_query.return_value,
            lat=33.5,
            lon=44.4,
            radius_km=150,
            time_window_hours=12,
            n_results=20,
        )

    def test_deduplicates_chunks_per_article(
        self,
        mock_chroma_store: MagicMock,
        mock_embedding_provider: MagicMock,
        sample_article,
    ) -> None:
        from rag.retriever import IntelRetriever
        # 5 chunks from the same article
        chunks = [
            Chunk(
                chunk_id=f"c{i}", article_url="https://example.com/same",
                text="text", source="reuters", published_at=time.time(),
                lat=33.5, lon=44.4, country="IQ", theme="MILITARY", chunk_index=i,
            )
            for i in range(5)
        ]
        mock_chroma_store.query_with_geo_filter.return_value = chunks
        retriever = IntelRetriever(mock_chroma_store, mock_embedding_provider)
        result = retriever.retrieve("conflict", 33.5, 44.4, 100, 24)
        # Should keep at most 2 chunks per article
        assert len(result) <= 2
