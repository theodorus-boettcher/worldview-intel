FROM python:3.11-slim

WORKDIR /app

# System dependencies for trafilatura, newspaper3k, spacy
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc g++ libxml2-dev libxslt-dev libffi-dev curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-local.txt .
RUN pip install --no-cache-dir -r requirements-local.txt \
    && python -m spacy download en_core_web_sm

COPY . .

RUN mkdir -p /app/data

ENV WORLDVIEW_DEPLOYMENT_MODE=local
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

ENTRYPOINT ["/app/docker/entrypoint.sh"]
