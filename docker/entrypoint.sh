#!/bin/bash
set -e

echo "Starting WorldView Intel API (mode: ${WORLDVIEW_DEPLOYMENT_MODE:-local})"

exec uvicorn api.app:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 1 \
    --loop uvloop \
    --log-level info
