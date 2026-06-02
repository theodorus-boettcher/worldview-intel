"""Tests for processing layer: chunker and geotagging."""
from __future__ import annotations

import time
from unittest.mock import MagicMock, patch

import pytest

from ingestion.models import Article
from processing.chunker import ArticleChunker, _make_chunk_id


class TestArticleChunker:
    def test_basic_chunking(self, sample_article: Article) -> None:
        chunker = ArticleChunker(chunk_size=50, chunk_overlap=10)
        chunks = chunker.chunk(sample_article)
        assert len(chunks) >= 1
        for c in chunks:
            assert c.article_url == sample_article.url
            assert c.source == sample_article.source
            assert "[Source: reuters]" in c.text

    def test_empty_body_returns_no_chunks(self, sample_article: Article) -> None:
        sample_article.body = ""
        chunker = ArticleChunker()
        chunks = chunker.chunk(sample_article)
        assert chunks == []

    def test_whitespace_only_body_returns_no_chunks(self, sample_article: Article) -> None:
        sample_article.body = "   \n\t  "
        chunker = ArticleChunker()
        chunks = chunker.chunk(sample_article)
        assert chunks == []

    def test_chunk_ids_are_stable(self, sample_article: Article) -> None:
        chunker = ArticleChunker(chunk_size=50, chunk_overlap=10)
        chunks1 = chunker.chunk(sample_article)
        chunks2 = chunker.chunk(sample_article)
        ids1 = [c.chunk_id for c in chunks1]
        ids2 = [c.chunk_id for c in chunks2]
        assert ids1 == ids2

    def test_chunk_id_is_16_chars(self) -> None:
        cid = _make_chunk_id("https://example.com/test", 0)
        assert len(cid) == 16

    def test_chunk_id_differs_by_index(self) -> None:
        assert _make_chunk_id("https://example.com/test", 0) != _make_chunk_id("https://example.com/test", 1)

    def test_context_prefix_contains_metadata(self, sample_article: Article) -> None:
        chunker = ArticleChunker(chunk_size=512, chunk_overlap=64)
        chunks = chunker.chunk(sample_article)
        assert len(chunks) >= 1
        first = chunks[0].text
        assert "[Source: reuters]" in first
        assert "[Country: IQ]" in first
        assert "[Title:" in first

    def test_chunks_carry_article_geo(self, sample_article: Article) -> None:
        sample_article.lat = 33.5
        sample_article.lon = 44.4
        chunker = ArticleChunker(chunk_size=512, chunk_overlap=64)
        chunks = chunker.chunk(sample_article)
        for c in chunks:
            assert c.lat == pytest.approx(33.5)
            assert c.lon == pytest.approx(44.4)

    def test_chunks_carry_primary_theme(self, sample_article: Article) -> None:
        sample_article.themes = ["MILITARY", "PROTEST"]
        chunker = ArticleChunker(chunk_size=512, chunk_overlap=64)
        chunks = chunker.chunk(sample_article)
        for c in chunks:
            assert c.theme == "MILITARY"

    def test_long_article_produces_multiple_chunks(self) -> None:
        long_body = " ".join(["word"] * 2000)
        article = Article(
            url="https://example.com/long",
            title="Long Article",
            body=long_body,
            source="test",
            published_at=time.time(),
            lat=None, lon=None, country=None,
            themes=[], raw_metadata={},
        )
        chunker = ArticleChunker(chunk_size=100, chunk_overlap=20)
        chunks = chunker.chunk(article)
        assert len(chunks) > 1


class TestGeoTagger:
    def test_uses_article_coords_at_confidence_1(self, sample_article: Article) -> None:
        from processing.geotagging import GeoTagger
        tagger = GeoTagger()
        tag = tagger.tag(sample_article)
        assert tag.lat == pytest.approx(33.5)
        assert tag.lon == pytest.approx(44.4)
        assert tag.confidence == pytest.approx(1.0)

    def test_returns_none_coords_when_no_geo_and_no_ner(self, sample_article_no_geo: Article) -> None:
        from processing.geotagging import GeoTagger
        tagger = GeoTagger()
        tagger._nlp = False   # disable NER
        # article has country=SY — should fall back to centroid
        tag = tagger.tag(sample_article_no_geo)
        assert tag.lat is not None    # Syria centroid should be found
        assert tag.country == "SY"
        assert tag.confidence < 1.0

    def test_centroid_lookup_known_country(self) -> None:
        from processing.geotagging import GeoTagger
        tagger = GeoTagger()
        coords = tagger._centroid_for_country("DE")
        assert coords is not None
        lat, lon = coords
        # Germany is roughly 51°N, 10°E
        assert 47 < lat < 55
        assert 5 < lon < 16

    def test_centroid_lookup_unknown_country(self) -> None:
        from processing.geotagging import GeoTagger
        tagger = GeoTagger()
        coords = tagger._centroid_for_country("XX")
        assert coords is None

    def test_centroid_lookup_by_full_name(self) -> None:
        from processing.geotagging import GeoTagger
        tagger = GeoTagger()
        coords = tagger._centroid_for_country("Germany")
        assert coords is not None

    def test_article_without_country_or_coords_returns_none(self) -> None:
        from processing.geotagging import GeoTagger
        article = Article(
            url="https://example.com/no-geo",
            title="No geo info",
            body="Some text without any location info.",
            source="test",
            published_at=time.time(),
            lat=None, lon=None, country=None,
            themes=[], raw_metadata={},
        )
        tagger = GeoTagger()
        tagger._nlp = False   # disable NER
        tag = tagger.tag(article)
        assert tag.lat is None
        assert tag.confidence == pytest.approx(0.0)
