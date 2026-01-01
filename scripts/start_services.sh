#!/usr/bin/env bash
# Start the evaluation server with GPU pool configuration
set -euo pipefail

SERVER_HOST=${SERVER_HOST:-0.0.0.0}
SERVER_PORT=${SERVER_PORT:-8000}
VLM_DEVICES=${VLM_DEVICES:-0}
IMAGE_GEN_DEVICES=${IMAGE_GEN_DEVICES:-0}

# Export for server startup
export VLM_DEVICES
export IMAGE_GEN_DEVICES
export GEMINI_API_KEY="${GEMINI_API_KEY:-}"

log() {
  printf '[launcher] %s\n' "$1"
}

log "Starting server with VLM_DEVICES=${VLM_DEVICES}, IMAGE_GEN_DEVICES=${IMAGE_GEN_DEVICES}"
log "Server will be available at http://${SERVER_HOST}:${SERVER_PORT}"

exec uvicorn scenic_eval.server:app \
    --host "${SERVER_HOST}" \
    --port "${SERVER_PORT}" \
    "$@"
