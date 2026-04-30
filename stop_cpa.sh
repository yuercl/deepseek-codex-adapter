#!/bin/bash
# Stop CPA — Codex Proxy Adapter for DeepSeek
# Usage: ./stop_cpa.sh

DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$DIR/cpa.pid"

if [ ! -f "$PID_FILE" ]; then
  echo "CPA PID file not found ($PID_FILE). Is CPA running?"
  pkill -f "python3.*cpa.py" 2>/dev/null && echo "Killed CPA process by name." || echo "No CPA process found."
  exit 0
fi

PID=$(cat "$PID_FILE")

if kill "$PID" 2>/dev/null; then
  echo "CPA (PID $PID) stopped."
else
  echo "CPA (PID $PID) not running. Cleaning up stale PID file."
fi

rm -f "$PID_FILE"
