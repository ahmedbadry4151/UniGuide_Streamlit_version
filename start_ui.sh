#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Start the API in the background if it is not already running
if curl -sf -m 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "API already running on http://127.0.0.1:8000"
else
  ./.venv/bin/uvicorn api:app --host 127.0.0.1 --port 8000 >/tmp/svu_rag_api.log 2>&1 &
  echo "Started API in the background (log: /tmp/svu_rag_api.log)"
fi

exec ./.venv/bin/streamlit run test_ui/streamlit_app.py
