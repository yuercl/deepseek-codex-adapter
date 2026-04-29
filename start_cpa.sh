#!/bin/bash
# Start CPA — Codex Proxy Adapter for DeepSeek
# Usage: ./start_cpa.sh [port]

PORT="${1:-8080}"
DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON_BIN="$DIR/.venv/bin/python"

export CPA_PORT="$PORT"

if [ ! -x "$PYTHON_BIN" ]; then
  echo "Python virtualenv not found: $PYTHON_BIN"
  echo "Run:"
  echo "  python3 -m venv .venv"
  echo "  ./.venv/bin/pip install -r requirements.txt"
  exit 1
fi

echo "Starting CPA on port $PORT ..."
exec "$PYTHON_BIN" "$DIR/cpa.py"
