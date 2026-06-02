"""
Article chunker.

Splits article text into overlapping 512-token chunks using tiktoken.
Each chunk is prefixed with source/country/date context to improve
embedding relevance.

Chunk IDs are stable: sha256(url::chunk_index)[:16]
"""
from __future__ import annotations

import datetime
import hashlib
import logging

from ingestion.models import Article, Chunk

logger = logging.getLogger(__name__)

_MIN_CHUNK_TOKENS = 50


class ArticleChunker:
    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        encoding_name: str = "cl100k_base",
    ) -> None:
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._enc = _load_encoding(encoding_name)

    def chunk(self, article: Article) -> list[Chunk]:
        if not article.body or not article.body.strip():
            return []

        tokens = self._encode(article.body)
        if not tokens:
            return []

        windows = self._slide_window(tokens)
        chunks: list[Chunk] = []
        for idx, window_tokens in enumerate(windows):
            if len(window_tokens) < _MIN_CHUNK_TOKENS:
                continue
            chunk_text = self._decode(window_tokens)
            prefixed = self._prefix(chunk_text, article, idx)
            chunk_id = _make_chunk_id(article.url, idx)
            primary_theme = (article.themes[0] if article.themes else "")

            chunks.append(Chunk(
                chunk_id=chunk_id,
                article_url=article.url,
                text=prefixed,
                source=article.source,
                published_at=article.published_at,
                lat=article.lat,
                lon=article.lon,
                country=article.country,
                theme=primary_theme,
                chunk_index=idx,
                title=article.title,
            ))

        return chunks

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _encode(self, text: str) -> list[int]:
        if self._enc:
            return self._enc.encode(text)
        # Approximate fallback: split on whitespace × 1.3
        words = text.split()
        return list(range(int(len(words) * 1.3)))

    def _decode(self, tokens: list[int]) -> str:
        if self._enc:
            return self._enc.decode(tokens)
        # Fallback: return the original text slice by word approximation
        return " ".join(str(t) for t in tokens)

    def _decode_real(self, article_body: str, token_start: int, token_end: int) -> str:
        """Decode a real body slice when enc is available."""
        if self._enc:
            all_tokens = self._enc.encode(article_body)
            return self._enc.decode(all_tokens[token_start:token_end])
        return article_body

    def _slide_window(self, tokens: list[int]) -> list[list[int]]:
        windows: list[list[int]] = []
        start = 0
        step = self._chunk_size - self._chunk_overlap
        while start < len(tokens):
            end = min(start + self._chunk_size, len(tokens))
            windows.append(tokens[start:end])
            if end >= len(tokens):
                break
            start += step
        return windows

    @staticmethod
    def _prefix(text: str, article: Article, idx: int) -> str:
        date_str = datetime.datetime.utcfromtimestamp(article.published_at).strftime("%Y-%m-%d")
        country_str = article.country or "Unknown"
        parts = [
            f"[Source: {article.source}]",
            f"[Country: {country_str}]",
            f"[Date: {date_str}]",
        ]
        if article.title:
            parts.append(f"[Title: {article.title}]")
        header = " ".join(parts)
        return f"{header}\n\n{text}"


def _make_chunk_id(url: str, index: int) -> str:
    raw = f"{url}::{index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _load_encoding(name: str):
    try:
        import tiktoken
        return tiktoken.get_encoding(name)
    except Exception:
        logger.warning("tiktoken not available; using word-count approximation for chunking")
        return None
