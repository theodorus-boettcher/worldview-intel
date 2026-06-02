"""
Single source of truth for all configuration.

Usage:
    from config.config import get_config
    cfg = get_config()

Deployment mode is selected by the WORLDVIEW_DEPLOYMENT_MODE env var
(values: "local" or "colab"). The matching YAML is loaded from this
directory, then any WORLDVIEW_* env vars overlay specific fields.

Secrets (ACLED_API_KEY, NGROK_TOKEN) MUST come from env vars only —
they must never appear in YAML files.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import yaml


class DeploymentMode(str, Enum):
    LOCAL = "local"
    COLAB = "colab"


@dataclass
class OllamaConfig:
    base_url: str = "http://localhost:11434"
    llm_model: str = "hf.co/bartowski/Qwen3-4B-abliterated-GGUF:Q8_0"
    embed_model: str = "nomic-embed-text"
    timeout_seconds: int = 120


@dataclass
class ColabConfig:
    llm_model_id: str = "bartowski/Qwen3-32B-abliterated-GGUF"
    embed_model_id: str = "intfloat/e5-large-v2"
    load_in_4bit: bool = False
    # ngrok_token is read-only from env; never store in YAML
    ngrok_token: str = ""


@dataclass
class ChromaConfig:
    host: str = "localhost"
    port: int = 8000
    collection_name: str = "worldview_intel"


@dataclass
class IngestionConfig:
    interval_minutes: int = 15
    gdelt_themes: list[str] = field(default_factory=lambda: [
        "CRISISLEX_CRISISLEXREC",
        "MILITARY",
        "UKMH_DEFENSE_INDUSTRIES",
        "PROTEST",
        "TERROR",
    ])
    rss_feeds: dict[str, str] = field(default_factory=lambda: {
        "reuters": "https://feeds.reuters.com/reuters/worldNews",
        "ap": "https://rsshub.app/apnews/topics/world-news",
        "aljazeera": "https://www.aljazeera.com/xml/rss/all.xml",
        "tass": "https://tass.com/rss/v2.xml",
        "bbc": "http://feeds.bbci.co.uk/news/world/rss.xml",
    })
    acled_api_key: Optional[str] = None   # None = ACLED disabled
    acled_email: str = ""
    max_articles_per_run: int = 500
    full_text_semaphore_limit: int = 10   # concurrent trafilatura fetches
    dedupe_ttl_days: int = 30


@dataclass
class AppConfig:
    deployment_mode: DeploymentMode = DeploymentMode.LOCAL
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    colab: ColabConfig = field(default_factory=ColabConfig)
    chroma: ChromaConfig = field(default_factory=ChromaConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    log_level: str = "INFO"
    data_dir: str = "/app/data"           # writable dir for SQLite DBs


# ---------------------------------------------------------------------------
# YAML loader helpers
# ---------------------------------------------------------------------------

def _merge_dict(base: dict, overlay: dict) -> dict:
    """Recursively merge overlay into base (overlay wins)."""
    result = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(result.get(k), dict):
            result[k] = _merge_dict(result[k], v)
        else:
            result[k] = v
    return result


def _yaml_path_for_mode(mode: DeploymentMode) -> Path:
    config_dir = Path(__file__).parent
    return config_dir / f"{mode.value}.yaml"


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _apply_env_overlays(raw: dict) -> dict:
    """Apply WORLDVIEW_* env vars onto the raw config dict."""
    mapping = {
        "WORLDVIEW_LOG_LEVEL": ("log_level",),
        "WORLDVIEW_DATA_DIR": ("data_dir",),
        "WORLDVIEW_CHROMA_HOST": ("chroma", "host"),
        "WORLDVIEW_CHROMA_PORT": ("chroma", "port"),
        "WORLDVIEW_OLLAMA_BASE_URL": ("ollama", "base_url"),
        "WORLDVIEW_OLLAMA_LLM_MODEL": ("ollama", "llm_model"),
        "WORLDVIEW_OLLAMA_EMBED_MODEL": ("ollama", "embed_model"),
        "WORLDVIEW_INGEST_INTERVAL_MINUTES": ("ingestion", "interval_minutes"),
        "WORLDVIEW_MAX_ARTICLES_PER_RUN": ("ingestion", "max_articles_per_run"),
    }
    for env_key, path in mapping.items():
        val = os.environ.get(env_key)
        if val is None:
            continue
        # Cast integers
        try:
            val = int(val)
        except (ValueError, TypeError):
            pass
        if len(path) == 1:
            raw[path[0]] = val
        elif len(path) == 2:
            raw.setdefault(path[0], {})[path[1]] = val

    # Secrets — env-only
    acled_key = os.environ.get("ACLED_API_KEY") or os.environ.get("WORLDVIEW_ACLED_API_KEY")
    if acled_key:
        raw.setdefault("ingestion", {})["acled_api_key"] = acled_key
    acled_email = os.environ.get("ACLED_EMAIL") or os.environ.get("WORLDVIEW_ACLED_EMAIL")
    if acled_email:
        raw.setdefault("ingestion", {})["acled_email"] = acled_email

    ngrok_token = os.environ.get("NGROK_TOKEN") or os.environ.get("WORLDVIEW_NGROK_TOKEN")
    if ngrok_token:
        raw.setdefault("colab", {})["ngrok_token"] = ngrok_token

    return raw


def _build_config(raw: dict) -> AppConfig:
    """Construct AppConfig from a raw dict."""
    mode_str = raw.get("deployment_mode", "local")
    mode = DeploymentMode(mode_str)

    ollama_raw = raw.get("ollama", {})
    colab_raw = raw.get("colab", {})
    chroma_raw = raw.get("chroma", {})
    ingestion_raw = raw.get("ingestion", {})

    ollama = OllamaConfig(
        base_url=ollama_raw.get("base_url", OllamaConfig.base_url),
        llm_model=ollama_raw.get("llm_model", OllamaConfig.llm_model),
        embed_model=ollama_raw.get("embed_model", OllamaConfig.embed_model),
        timeout_seconds=int(ollama_raw.get("timeout_seconds", OllamaConfig.timeout_seconds)),
    )
    colab = ColabConfig(
        llm_model_id=colab_raw.get("llm_model_id", ColabConfig.llm_model_id),
        embed_model_id=colab_raw.get("embed_model_id", ColabConfig.embed_model_id),
        load_in_4bit=bool(colab_raw.get("load_in_4bit", ColabConfig.load_in_4bit)),
        ngrok_token=colab_raw.get("ngrok_token", ""),
    )
    chroma = ChromaConfig(
        host=chroma_raw.get("host", ChromaConfig.host),
        port=int(chroma_raw.get("port", ChromaConfig.port)),
        collection_name=chroma_raw.get("collection_name", ChromaConfig.collection_name),
    )
    default_ingest = IngestionConfig()
    ingestion = IngestionConfig(
        interval_minutes=int(ingestion_raw.get("interval_minutes", default_ingest.interval_minutes)),
        gdelt_themes=ingestion_raw.get("gdelt_themes", default_ingest.gdelt_themes),
        rss_feeds=ingestion_raw.get("rss_feeds", default_ingest.rss_feeds),
        acled_api_key=ingestion_raw.get("acled_api_key", None),
        acled_email=ingestion_raw.get("acled_email", ""),
        max_articles_per_run=int(ingestion_raw.get("max_articles_per_run", default_ingest.max_articles_per_run)),
        full_text_semaphore_limit=int(ingestion_raw.get("full_text_semaphore_limit", default_ingest.full_text_semaphore_limit)),
        dedupe_ttl_days=int(ingestion_raw.get("dedupe_ttl_days", default_ingest.dedupe_ttl_days)),
    )

    return AppConfig(
        deployment_mode=mode,
        ollama=ollama,
        colab=colab,
        chroma=chroma,
        ingestion=ingestion,
        log_level=raw.get("log_level", "INFO").upper(),
        data_dir=raw.get("data_dir", "/app/data"),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

_config_lock = threading.Lock()
_config_singleton: AppConfig | None = None


def load_config(yaml_path: Path | None = None) -> AppConfig:
    """Load config fresh (does NOT use singleton cache). Useful for tests."""
    mode_str = os.environ.get("WORLDVIEW_DEPLOYMENT_MODE", "local").lower()
    mode = DeploymentMode(mode_str)

    if yaml_path is None:
        yaml_path = _yaml_path_for_mode(mode)

    raw = _load_yaml(yaml_path)
    # mode from env always wins
    raw["deployment_mode"] = mode.value
    raw = _apply_env_overlays(raw)
    return _build_config(raw)


def get_config() -> AppConfig:
    """Return the cached singleton AppConfig, loading it on first call."""
    global _config_singleton
    if _config_singleton is not None:
        return _config_singleton
    with _config_lock:
        if _config_singleton is None:
            _config_singleton = load_config()
    return _config_singleton


def reset_config() -> None:
    """Reset the singleton (useful in tests)."""
    global _config_singleton
    with _config_lock:
        _config_singleton = None
