# DeepSeek Codex Adapter

[中文说明](README.zh-CN.md)

`DeepSeek Codex Adapter` is a small local proxy that lets Codex CLI talk to DeepSeek through an OpenAI-compatible `/v1/responses` interface.

Request flow:

```text
Codex CLI -> CPA (local adapter) -> DeepSeek API
```

The adapter handles:

- OpenAI Responses API -> DeepSeek Chat Completions conversion
- Streaming SSE output
- Function/tool calling
- DeepSeek thinking/reasoning mode
- Persistent local `reasoning_content` cache
- Session-scoped cache isolation using Codex `session_id`

## Features

- Supports `deepseek-v4-pro`
- Supports `deepseek-v4-flash`
- Persists reasoning state to `.cpa_state.json`
- Reuses reasoning for tool turns across process restarts
- Avoids cross-session cache pollution by namespacing cache entries with `session_id`
- Exposes `/health` and `/v1/models` endpoints for quick verification

## Requirements

- Python 3.10+
- A valid DeepSeek API key
- Codex CLI

## Install

Clone the repo and set up a virtual environment:

```bash
python3 -m venv .venv
./.venv/bin/pip install -U pip
./.venv/bin/pip install -r requirements.txt
```

## Configuration

Configuration is read in this order:

1. `.env` in the adapter directory
2. Process environment variables

Required:

```bash
export DEEPSEEK_API_BALANCE_KEY="your-deepseek-key"
```

Optional:

```bash
export CPA_HOST="0.0.0.0"
export CPA_PORT="8080"
export CPA_STATE_PATH=".cpa_state.json"
export CPA_DEBUG="0"
export DEEPSEEK_BASE="https://api.deepseek.com/v1"
```

Notes:

- `.env` values take precedence over exported shell variables.
- The adapter looks for `.env` next to `cpa.py`.
- Copy [.env.example](/data/deepseek-codex-adapter/.env.example) to `.env` and fill in your values.
- `CPA_STATE_PATH` controls where the reasoning cache is stored.
- `CPA_DEBUG=1` enables more verbose streaming logs.

Example setup:

```bash
cp .env.example .env
```

## Start The Adapter

```bash
./start_cpa.sh
```

Use a custom port:

```bash
./start_cpa.sh 8080
```

The server listens on:

```text
http://0.0.0.0:8080
```

If `.venv` is missing, the startup script now prints the exact setup commands and exits cleanly.

## Stop The Adapter

```bash
./stop_cpa.sh
```

The stop script reads the PID from `cpa.pid`, sends SIGTERM to the process, and cleans up the PID file. If the PID file is missing, it falls back to killing the process by name.

## Verify It Is Running

Health check:

```bash
curl http://127.0.0.1:8080/health
```

List models:

```bash
curl http://127.0.0.1:8080/v1/models
```

## Use With Codex CLI

Point Codex CLI's OpenAI-compatible endpoint at the local adapter.

Typical values:

- `base_url`: `http://127.0.0.1:8080/v1`
- `api_key`: any non-empty placeholder string
- model:
  - `deepseek-v4-pro`
  - `deepseek-v4-flash`

If you configure Codex through environment variables, a common setup is:

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="dummy"
```

If you use a Codex config file instead, set its API base URL to the same local endpoint.

## Direct Request Test

You can test the adapter without Codex first:

```bash
curl -N http://127.0.0.1:8080/v1/responses \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer dummy" \
  -d '{
    "model": "deepseek-v4-flash",
    "stream": true,
    "input": [
      {
        "type": "message",
        "role": "user",
        "content": [
          {
            "type": "input_text",
            "text": "9.11 and 9.8, which is greater?"
          }
        ]
      }
    ]
  }'
```

## Tests

Run the focused request-conversion tests:

```bash
./.venv/bin/pytest -q test_request_conversion.py
```

Run a syntax check:

```bash
python3 -m py_compile cpa.py
```

## Reasoning Cache

The adapter stores reasoning state in:

```text
.cpa_state.json
```

Current cache strategy:

- Tool reasoning is persisted as `session_id::call_id`
- Message reasoning is persisted as `session_id::content_text`

This keeps restart recovery while reducing cache collisions across Codex sessions.

## Troubleshooting

### DeepSeek returns 400: `reasoning_content` must be passed back

This usually means a thinking-mode tool turn is being replayed without the matching reasoning context.

Check these first:

1. The adapter is running the latest code.
2. The incoming request includes a usable `session_id` header.
3. `.cpa_state.json` exists and is writable.
4. You are not replaying stale tool history from a different Codex session.

### `start_cpa.sh` says `.venv/bin/python` is missing

Create the virtual environment and install dependencies:

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
```

## Repository Files

- `cpa.py`
- `start_cpa.sh`
- `stop_cpa.sh`
- `requirements.txt`
- `test_request_conversion.py`
- `test_cpa.py`
