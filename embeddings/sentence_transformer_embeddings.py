"""
SentenceTransformer embedding provider for Colab (GPU-accelerated).

Supports e5-large-v2 (1024d) and gte-large. The e5 model family requires
"passage: " prefix for documents and "query: " prefix for queries.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

_E5_MODELS = {
    "intfloat/e5-large-v2",
    "intfloat/e5-base-v2",
    "intfloat/e5-small-v2",
    "intfloat/multilingual-e5-large",
}


class SentenceTransformerEmbeddingProvider:
    """Batched GPU embedding via sentence-transformers."""

    def __init__(
        self,
        model_id: str = "intfloat/e5-large-v2",
        device: str = "cuda",
        batch_size: int = 64,
    ) -> None:
        self._model_id = model_id
        self._device = device
        self._batch_size = batch_size
        self._model = None
        self._is_e5 = model_id in _E5_MODELS

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required for Colab mode. "
                "Install it with: pip install sentence-transformers"
            ) from e
        logger.info("Loading embedding model %s on %s", self._model_id, self._device)
        self._model = SentenceTransformer(self._model_id, device=self._device)
        logger.info("Embedding model loaded (dim=%d)", self.dimension)

    def _maybe_prefix_doc(self, text: str) -> str:
        return f"passage: {text}" if self._is_e5 else text

    def _maybe_prefix_query(self, text: str) -> str:
        return f"query: {text}" if self._is_e5 else text

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self._load()
        prefixed = [self._maybe_prefix_doc(t) for t in texts]
        embeddings = self._model.encode(  # type: ignore[union-attr]
            prefixed,
            batch_size=self._batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        self._load()
        prefixed = self._maybe_prefix_query(text)
        embedding = self._model.encode(  # type: ignore[union-attr]
            [prefixed],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embedding[0].tolist()

    @property
    def dimension(self) -> int:
        self._load()
        return self._model.get_sentence_embedding_dimension()  # type: ignore[union-attr]
