"""Factory: select embedding provider based on deployment mode."""
from __future__ import annotations

from config.config import AppConfig, DeploymentMode
from embeddings.base import EmbeddingProvider
from embeddings.ollama_embeddings import OllamaEmbeddingProvider
from embeddings.sentence_transformer_embeddings import SentenceTransformerEmbeddingProvider


def build_embedding_provider(config: AppConfig) -> EmbeddingProvider:
    if config.deployment_mode == DeploymentMode.LOCAL:
        return OllamaEmbeddingProvider(
            base_url=config.ollama.base_url,
            model=config.ollama.embed_model,
        )
    else:
        return SentenceTransformerEmbeddingProvider(
            model_id=config.colab.embed_model_id,
        )
