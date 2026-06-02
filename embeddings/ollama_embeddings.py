"""
Ollama embedding provider using nomic-embed-text (768d).

Uses a sync httpx.Client since Ollama's REST API is synchronous.
Batches are processed in a ThreadPoolExecutor to parallelize requests.
A bounded LRU cache avoids re-embedding duplicate texts across runs.
"""
from __future__ import annotations

import hashlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

logger = logging.getLogger(__name__)

_CACHE_MAX = 10_000


class _LRUCache:
    """Simple thread-safe bounded LRU cache."""

    def __init__(self, maxsize: int) -> None:
        self._maxsize = maxsize
        self._cache: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> list[float] | None:
        with self._lock:
            val = self._cache.get(key)
            if val is not None:
                # Move to end (most recently used)
                self._cache[key] = self._cache.pop(key)
            return val

    def set(self, key: str, val: list[float]) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.pop(key)
            elif len(self._cache) >= self._maxsize:
                # Evict LRU
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = val


class OllamaEmbeddingProvider:
    """Embeds text via Ollama's /api/embeddings endpoint."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
        max_workers: int = 4,
        timeout: int = 60,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._max_workers = max_workers
        self._client = httpx.Client(timeout=timeout)
        self._cache = _LRUCache(_CACHE_MAX)
        self._dim: int | None = None

    def _embed_one(self, text: str) -> list[float]:
        cache_key = hashlib.sha256(text.encode()).hexdigest()
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        response = self._client.post(
            f"{self._base_url}/api/embeddings",
            json={"model": self._model, "prompt": text},
        )
        response.raise_for_status()
        embedding: list[float] = response.json()["embedding"]
        self._cache.set(cache_key, embedding)
        return embedding

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        results: list[list[float] | None] = [None] * len(texts)
        with ThreadPoolExecutor(max_workers=self._max_workers) as pool:
            futures = {pool.submit(self._embed_one, text): i for i, text in enumerate(texts)}
            for future in as_completed(futures):
                idx = futures[future]
                results[idx] = future.result()
        embeddings = [r for r in results if r is not None]
        if self._dim is None and embeddings:
            self._dim = len(embeddings[0])
        return embeddings  # type: ignore[return-value]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)

    @property
    def dimension(self) -> int:
        if self._dim is None:
            # Probe with a dummy text
            sample = self._embed_one("hello")
            self._dim = len(sample)
        return self._dim
