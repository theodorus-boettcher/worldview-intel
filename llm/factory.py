"""Factory: select LLM provider based on deployment mode."""
from __future__ import annotations

from config.config import AppConfig, DeploymentMode
from llm.base import LLMProvider
from llm.colab_provider import ColabLLMProvider
from llm.ollama_provider import OllamaLLMProvider


def build_llm_provider(config: AppConfig) -> LLMProvider:
    if config.deployment_mode == DeploymentMode.LOCAL:
        return OllamaLLMProvider(
            base_url=config.ollama.base_url,
            model=config.ollama.llm_model,
            timeout=config.ollama.timeout_seconds,
        )
    else:
        provider = ColabLLMProvider(
            model_id=config.colab.llm_model_id,
            load_in_4bit=config.colab.load_in_4bit,
        )
        # Load eagerly in Colab so the first request isn't slow
        provider.load()
        return provider
