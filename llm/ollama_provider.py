"""
Ollama LLM provider using /api/chat.

Synchronous (uses httpx.Client). FastAPI routes call this from a thread
pool via asyncio.run_in_executor so it doesn't block the event loop.
"""
from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)


class OllamaLLMProvider:
    """Calls Ollama's /api/chat endpoint with a system + user message."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "hf.co/bartowski/Qwen3-4B-abliterated-GGUF:Q8_0",
        timeout: int = 120,
        context_window: int = 8192,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._timeout = timeout
        self._context_window = context_window
        self._client = httpx.Client(timeout=timeout)

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.3,
    ) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "num_ctx": self._context_window,
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }
        logger.debug("Calling Ollama model=%s max_tokens=%d", self._model, max_tokens)
        try:
            response = self._client.post(f"{self._base_url}/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
            return data["message"]["content"]
        except httpx.HTTPStatusError as e:
            logger.error("Ollama HTTP error: %s", e)
            raise
        except Exception as e:
            logger.error("Ollama call failed: %s", e)
            raise

    def is_available(self) -> bool:
        """Check that Ollama is running and the model is loaded."""
        try:
            resp = self._client.get(f"{self._base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            tags = resp.json().get("models", [])
            model_names = [m.get("name", "") for m in tags]
            if self._model not in model_names:
                logger.warning(
                    "Model '%s' not found in Ollama. Available: %s",
                    self._model, model_names,
                )
            return True
        except Exception:
            return False
