#!/bin/bash
# Start CPA — Codex Proxy Adapter for DeepSeek
# Usage: ./start_cpa.sh [port]

PORT="${1:-8080}"
DIR="$(cd "$(dirname "$0")" && pwd)"

export CPA_PORT="$PORT"

echo "Starting CPA on port $PORT ..."
exec "$DIR/.venv/bin/python" "$DIR/cpa.py"
