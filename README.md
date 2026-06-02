# worldview-intel

An open-source geospatial OSINT intelligence module designed to integrate with [WorldView](https://github.com/bilawal-sidhu/worldview) (Bilawal Sidhu's geospatial command center, open-source release expected April 2026).

Adds an automatic intelligence analysis layer:
- **Ingestion** — GDELT (GEO + DOC APIs), RSS feeds (Reuters, AP, Al Jazeera, TASS, BBC), and optional ACLED conflict event data. Runs every 15 minutes.
- **Vector Store** — Articles are chunked, geotagged, and indexed into ChromaDB with spatial + temporal metadata.
- **RAG** — Given a query + geographic coordinates, retrieves relevant chunks and passes them to an abliterated LLM (no safety restrictions) to generate structured OSINT-style situation reports with source citations.
- **API** — FastAPI with endpoints for analysis, map overlay GeoJSON, and WorldView integration.

---

## Deployment Modes

| Mode | GPU | LLM | Embedding | Notes |
|------|-----|-----|-----------|-------|
| **Colab Pro A100 ⭐ Recommended** | A100 80GB | Qwen3-32B abliterated (FP16) | e5-large-v2 (1024d) | Best quality, public URL via ngrok |
| **Local** | 8GB+ | Qwen3-4B abliterated (Q8_0) | nomic-embed-text (768d) | Via Docker Compose + Ollama |

---

## Quick Start — Colab Pro (Recommended)

1. Open `notebooks/WorldView_Intel_Colab.ipynb` in Google Colab Pro.
2. Set Runtime → Change runtime type → **A100 GPU**.
3. Run all cells top to bottom (~15 min for model download on first run).
4. Cell 9 prints your public `ngrok` URL.
5. Paste the URL into WorldView settings under "Intel Module URL".

**Requirements for Colab:**
- Google Colab Pro+ with A100 80GB
- Free ngrok account at [ngrok.com](https://ngrok.com) (for the tunnel)
- Optional: ACLED API key at [acleddata.com](https://acleddata.com/register/)

---

## Quick Start — Local (Docker Compose)

### Prerequisites

1. **Docker + Docker Compose** installed
2. **Ollama** installed ([ollama.com/download](https://ollama.com/download))
3. Pull the required models:

```bash
# Abliterated LLM (~4.4GB)
ollama pull hf.co/bartowski/Qwen3-4B-abliterated-GGUF:Q8_0

# Embedding model (~300MB)
ollama pull nomic-embed-text
```

### Run

```bash
git clone https://github.com/theodorus-boettcher/worldview-intel
cd worldview-intel

# Optional: add ACLED credentials
export ACLED_API_KEY=your_key
export ACLED_EMAIL=your@email.com

docker compose up -d
```

The API will be available at **http://localhost:8000**.
ChromaDB management at **http://localhost:8001**.

### Configure WorldView (Local)

In WorldView settings, set the Intel Module URL to `http://localhost:8000`.

---

## API Reference

### `POST /analyze`

Generate an OSINT situation report for a geographic area.

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Military movements and conflict near eastern Ukraine",
    "lat": 48.5,
    "lon": 35.0,
    "radius_km": 200,
    "time_window_hours": 24
  }'
```

**Response:**
```json
{
  "threat_level": "HIGH",
  "report_markdown": "## Threat Assessment\nHIGH — ...",
  "key_actors": ["Russian Armed Forces", "Ukrainian Army"],
  "source_citations": [{"index": 1, "url": "...", "source": "reuters", ...}],
  "chunk_count": 18,
  "generated_at": 1711234567.0
}
```

### `GET /worldview/layer`

GeoJSON map overlay of recent geo-tagged events. Used by WorldView as a live data source.

```bash
curl "http://localhost:8000/worldview/layer?hours=6"
```

Returns a `FeatureCollection` with clustered event points, each with `threat_indicator` (CRITICAL/HIGH/MEDIUM/LOW), `chunk_count`, `theme`, and `published_at`.

**WorldView map layer config:**
```json
{
  "id": "worldview-intel",
  "type": "geojson",
  "source": "http://localhost:8000/worldview/layer?hours=6",
  "refresh_interval_seconds": 300
}
```

### `GET /health`

Connectivity and system health check. WorldView polls this to validate the connection.

### `GET /stats`

Ingest statistics: chunk counts, source breakdown, last run time.

### `POST /ingest/trigger`

Manually trigger an ingest cycle outside the 15-minute schedule.

---

## Architecture

```
GDELT GEO API ─┐
GDELT DOC API ─┤                      ┌─────────────┐
RSS Feeds ─────┼─► Deduplicator ──────► ArticleChunker
ACLED ─────────┘   (SQLite)           └──────┬──────┘
                                             │
                                        GeoTagger
                                     (spaCy → Nominatim
                                      → country centroid)
                                             │
                                      EmbeddingProvider
                                      LOCAL: Ollama
                                      COLAB: e5-large-v2
                                             │
                                        ChromaDB ◄──── geo-bbox filter
                                             │          + time window
                                             │          + semantic search
                                     IntelRetriever
                                             │
                                      PromptBuilder
                                    (numbered citations)
                                             │
                                       LLMProvider
                                      LOCAL: Ollama
                                      COLAB: transformers
                                             │
                                     SitRepGenerator
                                    (parse + structure)
                                             │
                                        FastAPI ──► WorldView
```

---

## Project Structure

```
worldview-intel/
├── ingestion/          # Data source clients + scheduler
│   ├── models.py       # Article, Chunk, SitRep dataclasses
│   ├── gdelt_geo.py    # GDELT GEO API (precise lat/lon events)
│   ├── gdelt_doc.py    # GDELT DOC API (full articles, theme-filtered)
│   ├── rss_feeds.py    # RSS: Reuters, AP, Al Jazeera, TASS, BBC
│   ├── acled.py        # ACLED conflict events (optional)
│   ├── deduplicator.py # SQLite URL deduplication
│   └── scheduler.py    # APScheduler 15-min ingest job
├── processing/         # Chunking + geotagging + pipeline
├── store/              # ChromaDB client + ingest tracker
├── rag/                # Retriever, prompt builder, sitrep generator
├── llm/                # Ollama + transformers LLM providers
├── embeddings/         # Ollama + sentence-transformers providers
├── api/                # FastAPI app, routes, schemas
├── config/             # YAML configs + country centroids
├── notebooks/          # Colab notebook (A100 deployment)
├── tests/              # pytest test suite
└── docker-compose.yml  # Local deployment
```

---

## Configuration

Configuration is loaded from `config/local.yaml` (local mode) or `config/colab.yaml` (Colab mode), selected by the `WORLDVIEW_DEPLOYMENT_MODE` environment variable.

**Key env vars:**

| Variable | Description |
|----------|-------------|
| `WORLDVIEW_DEPLOYMENT_MODE` | `local` or `colab` |
| `ACLED_API_KEY` | ACLED API key (optional) |
| `ACLED_EMAIL` | ACLED account email (required with API key) |
| `NGROK_TOKEN` | ngrok auth token (Colab mode only) |
| `WORLDVIEW_OLLAMA_BASE_URL` | Override Ollama URL (default: `http://localhost:11434`) |
| `WORLDVIEW_OLLAMA_LLM_MODEL` | Override LLM model name |
| `WORLDVIEW_CHROMA_HOST` | Override ChromaDB host |

---

## Development

```bash
# Install dev dependencies
pip install -r requirements-dev.txt
python -m spacy download en_core_web_sm

# Run tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=. --cov-report=term-missing

# Lint
ruff check .

# Type check
mypy .

# Run locally without Docker (requires Ollama + ChromaDB running)
WORLDVIEW_DEPLOYMENT_MODE=local \
WORLDVIEW_CHROMA_HOST=localhost \
WORLDVIEW_CHROMA_PORT=8000 \
uvicorn api.app:app --reload
```

---

## Abliterated Models

This project uses abliterated LLMs — models that have had safety refusals surgically removed via the [Heretic AI](https://huggingface.co/heretic-ai) technique. This is necessary for honest threat assessment without the model declining to analyze conflict scenarios.

**Recommended models:**

| Mode | Model | Source |
|------|-------|--------|
| Local (8GB GPU) | `Qwen3-4B-abliterated-GGUF:Q8_0` | [bartowski on HF](https://huggingface.co/bartowski) |
| Colab A100 80GB | `Qwen3-32B-abliterated-GGUF` | [bartowski on HF](https://huggingface.co/bartowski) |
| Colab A100 80GB (alt) | `Llama-3.1-70B-abliterated-GGUF` | [bartowski on HF](https://huggingface.co/bartowski) |

For local deployment, pull models via Ollama:
```bash
ollama pull hf.co/bartowski/Qwen3-4B-abliterated-GGUF:Q8_0
```

---

## WorldView Integration Details

When WorldView (expected open-source April 2026) is available, connect via:

1. **Map overlay**: Add `GET /worldview/layer` as a GeoJSON data source. Events appear as colored circles (red=CRITICAL, orange=HIGH, yellow=MEDIUM, green=LOW).

2. **Click-to-analyze**: When a user clicks or draws a region on the WorldView map, fire `POST /analyze` with the viewport center + zoom-derived radius. Render the returned markdown sitrep in a side panel.

3. **Health check**: WorldView can ping `GET /health` at settings-save time to validate connectivity.

---

## License

MIT
