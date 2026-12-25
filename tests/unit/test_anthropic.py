"""Unit tests for gateway/providers/anthropic.py (native Messages API 2026-10-21)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from gateway.providers.anthropic import AnthropicAdapter, map_stop_reason
from gateway.providers.base import ProviderError
from shared.models import ModelConfig

HAIKU_MODEL = ModelConfig(
    id="claude-haiku-5-5",
    provider="anthropic",
    input_usd_per_1m=0.10,
    output_usd_per_1m=0.50,
    quality_rank=4,
    default_ttft_ms=500,
    extra_params={"thinking": {"type": "disabled"}},
)


def _anthropic_sse(events: list[tuple[str, dict[str, Any]]]) -> httpx.Response:
    chunks: list[str] = []
    for event_name, payload in events:
        chunks.append(f"event: {event_name}\ndata: {json.dumps(payload)}\n\n")
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(chunks).encode("utf-8"),
    )


def test_stop_reason_mapping() -> None:
    assert map_stop_reason("end_turn") == "stop"
    assert map_stop_reason("stop_sequence") == "stop"
    assert map_stop_reason("max_tokens") == "length"
    assert map_stop_reason("tool_use") == "tool_calls"
    assert map_stop_reason("refusal") == "content_filter"


@pytest.mark.asyncio
async def test_anthropic_plain_payload_rules_and_tool_round_trip_with_merged_tool_results() -> None:
    captured_headers: list[dict[str, str]] = []
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(dict(request.headers))
        captured_bodies.append(json.loads(request.content.decode("utf-8")))
        if len(captured_bodies) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "msg_1",
                    "model": "claude-haiku-5-5",
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "thinking", "thinking": "internal"},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "get_order",
                            "input": {"order_code": "TOM-1001"},
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_2",
                            "name": "check_refund_policy",
                            "input": {"order_code": "TOM-1001"},
                        },
                    ],
                    "usage": {"input_tokens": 30, "output_tokens": 18},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_2",
                "model": "claude-haiku-5-5",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Refund approved."}],
                "usage": {"input_tokens": 60, "output_tokens": 10},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)

        turn1 = await adapter.complete(
            {
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "Check TOM-1001"},
                ],
                "temperature": 0.7,
                "top_p": 0.9,
                "top_k": 40,
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_order",
                            "description": "Fetch order",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
                "tool_choice": "required",
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "result",
                        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
                    },
                },
            },
            HAIKU_MODEL,
        )

        # Verify headers & payload rules
        assert captured_headers[0]["anthropic-version"] == "2026-10-21"
        assert captured_headers[0]["x-api-key"] == "sk-ant-fake"
        body1 = captured_bodies[0]
        assert body1["max_tokens"] == 1024
        assert body1["system"] == "Be concise."
        assert body1["thinking"] == {"type": "disabled"}
        assert body1["tool_choice"] == {"type": "any"}
        assert body1["output_config"] == {
            "format": {
                "type": "json_schema",
                "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            }
        }
        assert "temperature" not in body1
        assert "top_p" not in body1
        assert "top_k" not in body1

        # Verify OpenAI-shaped response with two tool calls
        choice1 = turn1.payload["choices"][0]
        assert choice1["finish_reason"] == "tool_calls"
        assert choice1["message"]["content"] is None
        assert len(choice1["message"]["tool_calls"]) == 2

        # Turn 2: consecutive role="tool" messages MUST be merged into ONE user message
        turn2 = await adapter.complete(
            {
                "messages": [
                    {"role": "user", "content": "Check TOM-1001"},
                    choice1["message"],
                    {"role": "tool", "tool_call_id": "toolu_1", "content": '{"delivered": true}'},
                    {"role": "tool", "tool_call_id": "toolu_2", "content": '{"eligible": true}'},
                ]
            },
            HAIKU_MODEL,
        )
        body2 = captured_bodies[1]
        assert len(body2["messages"]) == 3
        assert body2["messages"][1]["role"] == "assistant"
        assert body2["messages"][2]["role"] == "user"
        assert body2["messages"][2]["content"] == [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": '{"delivered": true}'},
            {"type": "tool_result", "tool_use_id": "toolu_2", "content": '{"eligible": true}'},
        ]
        assert turn2.payload["choices"][0]["message"]["content"] == "Refund approved."
        assert turn2.payload["choices"][0]["finish_reason"] == "stop"


@pytest.mark.asyncio
async def test_anthropic_rejects_prefill_and_maps_529_to_server_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(529, json={"error": {"message": "Overloaded"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)

        with pytest.raises(ProviderError) as prefill_err:
            await adapter.complete(
                {
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Prefill"},
                    ]
                },
                HAIKU_MODEL,
            )
        assert prefill_err.value.kind == "bad_request"
        assert prefill_err.value.status == 400

        with pytest.raises(ProviderError) as overloaded_err:
            await adapter.complete(
                {"messages": [{"role": "user", "content": "Hello"}]},
                HAIKU_MODEL,
            )
        assert overloaded_err.value.kind == "server_error"
        assert overloaded_err.value.status == 529


@pytest.mark.asyncio
async def test_anthropic_stream_split_tool_args_and_independent_tool_indexing() -> None:
    # Block 0 is thinking (ignored), block 1 is tool_use #0, block 2 is tool_use #1.
    # OpenAI tool_calls[].index MUST be 0 and 1 (not Anthropic's block indexes 1 and 2).
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_stream_1",
                    "model": "claude-haiku-5-5",
                    "usage": {"input_tokens": 22},
                },
            },
        ),
        ("ping", {"type": "ping"}),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking"}},
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "secret thought"},
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {"type": "tool_use", "id": "tu_0", "name": "get_order"},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '{"order_code":'},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "input_json_delta", "partial_json": '"TOM-1001"}'},
            },
        ),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {"type": "tool_use", "id": "tu_1", "name": "check_refund_policy"},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "input_json_delta", "partial_json": '{"order_code":"TOM-1001"}'},
            },
        ),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 19},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _req: _anthropic_sse(events))
    ) as client:
        adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
        chunks = [
            c
            async for c in adapter.stream(
                {"messages": [{"role": "user", "content": "Check TOM-1001"}]},
                HAIKU_MODEL,
            )
        ]

    args_by_idx: dict[int, str] = {}
    names_by_idx: dict[int, str] = {}
    finish_reason = None
    for ch in chunks:
        for choice in ch.data.get("choices") or []:
            if choice.get("finish_reason"):
                finish_reason = choice["finish_reason"]
            for tc in (choice.get("delta") or {}).get("tool_calls") or []:
                idx = tc["index"]
                if tc.get("function", {}).get("name"):
                    names_by_idx[idx] = tc["function"]["name"]
                args_by_idx[idx] = args_by_idx.get(idx, "") + tc["function"].get("arguments", "")

    assert sorted(names_by_idx.keys()) == [0, 1]
    assert names_by_idx == {0: "get_order", 1: "check_refund_policy"}
    assert json.loads(args_by_idx[0]) == {"order_code": "TOM-1001"}
    assert json.loads(args_by_idx[1]) == {"order_code": "TOM-1001"}
    assert finish_reason == "tool_calls"
    assert chunks[-1].is_usage_only is True
    assert chunks[-1].usage is not None
    assert chunks[-1].usage.prompt_tokens == 22
    assert chunks[-1].usage.completion_tokens == 19
    assert chunks[-1].usage.total_tokens == 41


@pytest.mark.asyncio
async def test_anthropic_mid_stream_error_and_client_disconnect() -> None:
    # 1. Mid-stream error event
    err_events = [
        (
            "message_start",
            {"type": "message_start", "message": {"id": "m1", "model": "claude-haiku-5-5"}},
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hello"},
            },
        ),
        ("error", {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}),
    ]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _req: _anthropic_sse(err_events))
    ) as client:
        adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
        gen = adapter.stream({"messages": [{"role": "user", "content": "Hi"}]}, HAIKU_MODEL)
        first = await anext(gen)
        assert first.data["choices"][0]["delta"]["content"] == "Hello"
        with pytest.raises(ProviderError) as exc_info:
            await anext(gen)
        assert exc_info.value.kind == "stream_error"

    # 2. Client disconnect closes upstream stream
    closed = False

    class TrackingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'event: content_block_delta\n'
                b'data: {"type":"content_block_delta","index":0,'
                b'"delta":{"type":"text_delta","text":"one"}}\n\n'
            )
            yield (
                b'event: content_block_delta\n'
                b'data: {"type":"content_block_delta","index":0,'
                b'"delta":{"type":"text_delta","text":"two"}}\n\n'
            )

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, stream=TrackingStream()))
    ) as client:
        adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
        gen = adapter.stream({"messages": [{"role": "user", "content": "Hi"}]}, HAIKU_MODEL)
        chunk = await anext(gen)
        assert chunk.data["choices"][0]["delta"]["content"] == "one"
        assert not closed
        await gen.aclose()
        assert closed


@pytest.mark.asyncio
async def test_anthropic_translation_edge_cases_and_transport_errors() -> None:
    from gateway.providers.anthropic import translate_messages, translate_tool_choice

    assert translate_tool_choice("auto") == {"type": "auto"}
    assert translate_tool_choice("none") == {"type": "none"}
    assert translate_tool_choice({"type": "function", "function": {"name": "get_order"}}) == {
        "type": "tool",
        "name": "get_order",
    }

    # System list parts + consecutive user messages merged + unsupported role rejected
    sys_text, msgs = translate_messages(
        [
            {"role": "system", "content": [{"type": "text", "text": "Rule 1"}]},
            {"role": "user", "content": [{"type": "text", "text": "Part A"}]},
            {"role": "user", "content": "Part B"},
        ]
    )
    assert sys_text == "Rule 1"
    assert len(msgs) == 1
    assert msgs[0]["content"] == [
        {"type": "text", "text": "Part A"},
        {"type": "text", "text": "Part B"},
    ]

    with pytest.raises(ProviderError) as bad_role:
        translate_messages([{"role": "unknown_role", "content": "hi"}])
    assert bad_role.value.status == 400

    with pytest.raises(ProviderError) as sys_only:
        translate_messages([{"role": "system", "content": "only system"}])
    assert sys_only.value.status == 400

    # stop_sequences string & list + max_completion_tokens
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="bad-json"))
    ) as client:
        adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
        p1 = adapter.build_payload(
            {
                "messages": [{"role": "user", "content": "hi"}],
                "stop": "END",
                "max_completion_tokens": 256,
            },
            HAIKU_MODEL,
            stream=False,
        )
        assert p1["stop_sequences"] == ["END"]
        assert p1["max_tokens"] == 256

        p2 = adapter.build_payload(
            {"messages": [{"role": "user", "content": "hi"}], "stop": ["A", "B"]},
            HAIKU_MODEL,
            stream=False,
        )
        assert p2["stop_sequences"] == ["A", "B"]

        with pytest.raises(ProviderError) as bad_json:
            await adapter.complete({"messages": [{"role": "user", "content": "hi"}]}, HAIKU_MODEL)
        assert bad_json.value.kind == "server_error"

    # Timeout & ConnectError on complete() and stream()
    for exc_to_raise, expected_kind in (
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.ConnectError("refused"), "connection"),
    ):
        def _raise(_r: httpx.Request, e: Exception = exc_to_raise) -> httpx.Response:
            raise e

        async with httpx.AsyncClient(transport=httpx.MockTransport(_raise)) as client:
            adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
            with pytest.raises(ProviderError) as err:
                await adapter.complete({"messages": [{"role": "user", "content": "hi"}]}, HAIKU_MODEL)
            assert err.value.kind == expected_kind

            with pytest.raises(ProviderError) as serr:
                async for _ in adapter.stream(
                    {"messages": [{"role": "user", "content": "hi"}]}, HAIKU_MODEL
                ):
                    pass
            assert serr.value.kind == expected_kind

    # Non-200 HTTP on stream() and malformed SSE JSON on stream()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(529, json={"error": {"message": "busy"}}))
    ) as client:
        adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
        with pytest.raises(ProviderError) as err:
            async for _ in adapter.stream(
                {"messages": [{"role": "user", "content": "hi"}]}, HAIKU_MODEL
            ):
                pass
        assert err.value.kind == "server_error"
        assert err.value.status == 529

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, content=b"event: message_start\ndata: {bad\n\n")
        )
    ) as client:
        adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
        with pytest.raises(ProviderError) as err:
            async for _ in adapter.stream(
                {"messages": [{"role": "user", "content": "hi"}]}, HAIKU_MODEL
            ):
                pass
        assert err.value.kind == "stream_error"
