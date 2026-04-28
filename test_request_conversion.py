#!/usr/bin/env python3

from cpa import (
    _build_output,
    _message_reasoning_cache,
    _remember_message_reasoning,
    _remember_tool_reasoning,
    _tool_reasoning_cache,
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
    })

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
    )

    assert output == [
        {
            "type": "function_call",
            "id": "call_1",
            "call_id": "call_1",
            "name": "exec_command",
            "arguments": "{\"cmd\":\"ls\"}",
            "status": "completed",
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": ""}],
            "reasoning_content": "inspect workspace first",
        },
    ]


def test_cached_reasoning_is_reused_when_codex_does_not_send_it():
    _tool_reasoning_cache.clear()
    _remember_tool_reasoning("call_123", "inspect workspace first")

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
    })

    assert payload["messages"][1]["reasoning_content"] == "inspect workspace first"


def test_cached_message_reasoning_is_reused_for_assistant_output_text():
    _message_reasoning_cache.clear()
    _remember_message_reasoning("项目结构很简单", "I already inspected the workspace")

    payload = responses_to_chat({
        "model": "deepseek-v4-flash",
        "input": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "项目结构很简单"}],
            },
        ],
    })

    assert payload["messages"][0]["reasoning_content"] == "I already inspected the workspace"
