#!/usr/bin/env python3
"""Test CPA adapter end-to-end, simulating Codex CLI requests."""

import json
import urllib.request
import sys

CPA_URL = "http://localhost:8080"


def test_health():
    print("=== Test: Health ===")
    r = json.loads(urllib.request.urlopen(f"{CPA_URL}/health").read())
    assert r["status"] == "ok", f"Health failed: {r}"
    print(f"  OK — models: {r['models']}")


def test_models():
    print("=== Test: Model List ===")
    r = json.loads(urllib.request.urlopen(f"{CPA_URL}/v1/models").read())
    assert r["object"] == "list"
    model_ids = [m["id"] for m in r["data"]]
    print(f"  OK — models: {model_ids}")


def test_non_streaming():
    print("=== Test: Non-streaming request ===")
    body = json.dumps({
        "model": "deepseek-v4-flash",
        "input": [{"role": "user", "content": "say hello in 3 words"}],
        "max_output_tokens": 500,
    }).encode()
    req = urllib.request.Request(
        f"{CPA_URL}/v1/responses",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    r = json.loads(urllib.request.urlopen(req).read())
    assert r["object"] == "response", f"Not a response object: {r}"
    assert r["status"] == "completed"
    assert len(r["output"]) > 0, f"Empty output: {r}"
    text = r["output"][0]["content"][0]["text"]
    print(f"  OK — response: {text}")


def test_streaming():
    print("=== Test: Streaming request ===")
    body = json.dumps({
        "model": "deepseek-v4-flash",
        "input": [{"role": "user", "content": "say hello"}],
        "stream": True,
        "max_output_tokens": 200,
    }).encode()
    req = urllib.request.Request(
        f"{CPA_URL}/v1/responses",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    resp = urllib.request.urlopen(req, timeout=30)

    event_count = 0
    text_done = False
    completed = False
    reasoning = False

    for line in resp:
        line = line.decode().strip()
        if not line.startswith("data: "):
            continue
        event_count += 1
        data = json.loads(line[6:])
        t = data.get("type", "")

        if t == "response.reasoning.delta":
            reasoning = True
        if t == "response.output_text.done":
            text_done = True
            print(f"  Text done: \"{data['text']}\"")
        if t == "response.completed":
            completed = True

    print(f"  Events received: {event_count}")
    assert event_count > 5, f"Too few events: {event_count}"
    assert text_done, "Missing output_text.done event"
    assert completed, "Missing completed event"
    print(f"  Had reasoning: {reasoning}")
    print("  OK — streaming works")


def test_thinking_mode():
    print("=== Test: Thinking mode ===")
    body = json.dumps({
        "model": "deepseek-v4-flash",
        "input": [{"role": "user", "content": "solve 23 * 47"}],
        "reasoning": {"effort": "high"},
        "stream": True,
        "max_output_tokens": 1000,
    }).encode()
    req = urllib.request.Request(
        f"{CPA_URL}/v1/responses",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    resp = urllib.request.urlopen(req, timeout=60)

    reasoning_count = 0
    text_count = 0

    for line in resp:
        line = line.decode().strip()
        if not line.startswith("data: "):
            continue
        data = json.loads(line[6:])
        t = data.get("type", "")
        if t == "response.reasoning.delta":
            reasoning_count += 1
        elif t == "response.output_text.delta":
            text_count += 1

    print(f"  Reasoning deltas: {reasoning_count}, Text deltas: {text_count}")
    assert reasoning_count > 0, "No reasoning content emitted!"
    assert text_count > 0, "No text content emitted!"
    print("  OK — thinking mode works")


if __name__ == "__main__":
    tests = [
        test_health,
        test_models,
        test_non_streaming,
        test_streaming,
        test_thinking_mode,
    ]

    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:
            print(f"  FAIL: {e}")
            failed += 1

    print(f"\n{'='*40}")
    if failed:
        print(f"FAILED: {failed}/{len(tests)} tests failed")
        sys.exit(1)
    else:
        print(f"ALL {len(tests)} TESTS PASSED")
