"""
Colab LLM provider using HuggingFace transformers.

Loads an abliterated model (e.g., Qwen3-32B) in FP16 on A100 80GB,
or in 4-bit NF4 quantization if load_in_4bit=True.

Model is loaded lazily on first generate() call (or explicitly via load()).
"""
from __future__ import annotations

import logging
import threading

logger = logging.getLogger(__name__)


class ColabLLMProvider:
    """Runs inference locally via transformers on GPU."""

    def __init__(
        self,
        model_id: str = "bartowski/Qwen3-32B-abliterated-GGUF",
        load_in_4bit: bool = False,
        device_map: str = "auto",
        max_new_tokens: int = 2048,
    ) -> None:
        self._model_id = model_id
        self._load_in_4bit = load_in_4bit
        self._device_map = device_map
        self._max_new_tokens = max_new_tokens
        self._model = None
        self._tokenizer = None
        self._load_lock = threading.Lock()

    def load(self) -> None:
        """Explicitly download and load the model. Safe to call multiple times."""
        with self._load_lock:
            if self._model is not None:
                return
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            except ImportError as e:
                raise ImportError(
                    "transformers and torch are required for Colab mode."
                ) from e

            logger.info("Loading tokenizer for %s", self._model_id)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._model_id, trust_remote_code=True
            )

            quant_config = None
            if self._load_in_4bit:
                quant_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                logger.info("Loading model in 4-bit NF4 quantization")
            else:
                logger.info("Loading model in FP16")

            self._model = AutoModelForCausalLM.from_pretrained(
                self._model_id,
                quantization_config=quant_config,
                torch_dtype=None if self._load_in_4bit else "auto",
                device_map=self._device_map,
                trust_remote_code=True,
            )
            self._model.eval()
            logger.info("Model loaded successfully")

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 2048,
        temperature: float = 0.3,
    ) -> str:
        if self._model is None:
            self.load()

        import torch

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        # apply_chat_template handles model-specific formatting
        input_ids = self._tokenizer.apply_chat_template(  # type: ignore[union-attr]
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(self._model.device)  # type: ignore[union-attr]

        with torch.no_grad():
            output_ids = self._model.generate(  # type: ignore[union-attr]
                input_ids,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self._tokenizer.eos_token_id,  # type: ignore[union-attr]
            )

        # Decode only the newly generated tokens
        new_tokens = output_ids[0][input_ids.shape[-1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)  # type: ignore[union-attr]
