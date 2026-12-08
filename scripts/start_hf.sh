#!/usr/bin/env bash
set -euo pipefail

export API_BASE_URL="${API_BASE_URL:-http://127.0.0.1:8000}"
export HF_HOME="${HF_HOME:-/app/artifacts/hf_cache}"
mkdir -p /app/artifacts/models /app/artifacts/cache /app/artifacts/mlruns "$HF_HOME"

echo "[HF-Space] Starting FastAPI backend on 127.0.0.1:8000 ..."
uvicorn backend.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

# Wait for FastAPI health endpoint
for i in $(seq 1 30); do
  if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" 2>/dev/null; then
    echo "[HF-Space] FastAPI backend is healthy."
    break
  fi
  sleep 1
done

echo "[HF-Space] Starting Streamlit dashboard on 0.0.0.0:7860 ..."
exec streamlit run frontend/app.py \
  --server.port 7860 \
  --server.address 0.0.0.0 \
  --server.headless true \
  --server.enableCORS false \
  --server.enableXsrfProtection false
