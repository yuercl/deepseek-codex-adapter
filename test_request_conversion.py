#!/usr/bin/env python3

from cpa import (
    CPA_STATE_PATH,
    _build_output,
    _load_state,
    _message_reasoning_cache,
    _remember_message_reasoning,
    _remember_tool_reasoning,
    _tool_reasoning_cache,
    build_responses_response,
    responses_to_chat,
)


def test_function_call_history_is_converted_for_deepseek():
    payload = responses_to_chat({
        "model": "deepseek-v4-flash",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "list files"}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [],
                "reasoning_content": "need to inspect filesystem",
            },
            {
                "type": "function_call",
                "id": "fc_123",
                "call_id": "call_123",
                "name": "exec_command",
                "arguments": "{\"cmd\":\"ls\"}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_123",
                "output": "{\"stdout\":\"a.py\"}",
            },
        ],
    }, session_id="session-a")

    assert payload["messages"] == [
        {"role": "user", "content": "list files"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "need to inspect filesystem",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "exec_command",
                        "arguments": "{\"cmd\":\"ls\"}",
                    },
                }
            ],
        },
        {
            "role": "tool",
            "content": "{\"stdout\":\"a.py\"}",
            "tool_call_id": "call_123",
        },
    ]


def test_build_output_keeps_reasoning_message_for_tool_turns():
    output = _build_output(
        msg_is_open=False,
        full_text="",
        full_reasoning="inspect workspace first",
        pending_tool_calls={
            0: {
                "id": "call_1",
                "name": "exec_command",
                "arguments": "{\"cmd\":\"ls\"}",
                "item_open": True,
                "delta_open": True,
            }
        },
        message_id="msg_1",
    )

    assert output == [
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "content": [{"type": "output_text", "text": ""}],
            "reasoning_content": "inspect workspace first",
        },
        {
            "type": "function_call",
            "id": "call_1",
            "call_id": "call_1",
            "name": "exec_command",
            "arguments": "{\"cmd\":\"ls\"}",
            "status": "completed",
        },
    ]


def test_non_streaming_response_keeps_reasoning_on_message_item():
    result = build_responses_response({
        "choices": [
            {
                "message": {
                    "content": "项目结构很简单",
                    "reasoning_content": "I already inspected the workspace",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "exec_command",
                                "arguments": "{\"cmd\":\"ls\"}",
                            },
                        }
                    ],
                }
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }, "deepseek-v4-flash", session_id="session-a")

    assert result["output"][0]["type"] == "message"
    assert result["output"][0]["id"].startswith("msg_")
    assert result["output"][0]["role"] == "assistant"
    assert result["output"][0]["content"] == [{"type": "output_text", "text": "项目结构很简单"}]
    assert result["output"][0]["reasoning_content"] == "I already inspected the workspace"
    assert result["output"][1]["type"] == "function_call"


def test_cached_reasoning_is_reused_when_codex_does_not_send_it():
    _tool_reasoning_cache.clear()
    _remember_tool_reasoning("session-a", "call_123", "inspect workspace first")

    payload = responses_to_chat({
        "model": "deepseek-v4-flash",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "list files"}],
            },
            {
                "type": "function_call",
                "call_id": "call_123",
                "name": "exec_command",
                "arguments": "{\"cmd\":\"ls\"}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_123",
                "output": "{\"stdout\":\"a.py\"}",
            },
        ],
    }, session_id="session-a")

    assert payload["messages"][1]["reasoning_content"] == "inspect workspace first"


def test_cached_message_reasoning_is_reused_for_assistant_output_text():
    _message_reasoning_cache.clear()
    _remember_message_reasoning("session-a", "项目结构很简单", "I already inspected the workspace")

    payload = responses_to_chat({
        "model": "deepseek-v4-flash",
        "input": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "项目结构很简单"}],
            },
        ],
    }, session_id="session-a")

    assert payload["messages"][0]["reasoning_content"] == "I already inspected the workspace"


def test_cached_reasoning_is_isolated_by_session():
    _tool_reasoning_cache.clear()
    _remember_tool_reasoning("session-a", "call_123", "inspect workspace first")

    payload = responses_to_chat({
        "model": "deepseek-v4-flash",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "list files"}],
            },
            {
                "type": "function_call",
                "call_id": "call_123",
                "name": "exec_command",
                "arguments": "{\"cmd\":\"ls\"}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_123",
                "output": "{\"stdout\":\"a.py\"}",
            },
        ],
    }, session_id="session-b")

    assert "reasoning_content" not in payload["messages"][1]


def test_state_persistence_round_trip():
    original_state_path = CPA_STATE_PATH
    temp_state_path = original_state_path.parent / ".cpa_state.test.json"

    import cpa

    cpa.CPA_STATE_PATH = temp_state_path
    try:
        _tool_reasoning_cache.clear()
        _message_reasoning_cache.clear()
        _remember_tool_reasoning("session-a", "call_999", "persist tool reasoning")
        _remember_message_reasoning("session-a", "persist text", "persist message reasoning")

        _tool_reasoning_cache.clear()
        _message_reasoning_cache.clear()
        _load_state()

        assert _tool_reasoning_cache["session-a::call_999"] == "persist tool reasoning"
        assert _message_reasoning_cache["session-a::persist text"] == "persist message reasoning"
    finally:
        cpa.CPA_STATE_PATH = original_state_path
        if temp_state_path.exists():
            temp_state_path.unlink()
