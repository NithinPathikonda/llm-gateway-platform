"""Unit tests for gateway/providers/openai_compat.py (Gemini & Groq)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from gateway.providers.base import ProviderError
from gateway.providers.openai_compat import OpenAICompatAdapter
from shared.models import ModelConfig

GEMINI_MODEL = ModelConfig(
    id="gemini-2.5-flash-lite",
    provider="gemini",
    input_usd_per_1m=0.10,
    output_usd_per_1m=0.40,
    quality_rank=2,
    default_ttft_ms=450,
    extra_params={"reasoning_effort": "none"},
)


def _sse_response(events: list[str]) -> httpx.Response:
    body = "".join(f"data: {e}\n\n" for e in events).encode("utf-8")
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)


@pytest.mark.asyncio
async def test_openai_compat_plain_and_tool_round_trip() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if len(captured_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": "gemini-2.5-flash-lite",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_order",
                                            "arguments": '{"order_code":"TOM-1001"}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "model": "gemini-2.5-flash-lite",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Order TOM-1001 is delivered."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 25, "completion_tokens": 7, "total_tokens": 32},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake-gemini-key",
            http_client=client,
        )
        turn1 = await adapter.complete(
            {
                "messages": [{"role": "user", "content": "Where is TOM-1001?"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "get_order", "parameters": {"type": "object"}},
                    }
                ],
                "unknown_client_field": "must-not-be-forwarded",
            },
            GEMINI_MODEL,
        )
        assert turn1.payload["choices"][0]["finish_reason"] == "tool_calls"
        assert captured_payloads[0]["reasoning_effort"] == "none"
        assert "unknown_client_field" not in captured_payloads[0]

        tool_call = turn1.payload["choices"][0]["message"]["tool_calls"][0]
        turn2 = await adapter.complete(
            {
                "messages": [
                    {"role": "user", "content": "Where is TOM-1001?"},
                    turn1.payload["choices"][0]["message"],
                    {
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "content": '{"status":"delivered"}',
                    },
                ]
            },
            GEMINI_MODEL,
        )
        assert turn2.payload["choices"][0]["message"]["content"] == "Order TOM-1001 is delivered."
        assert turn2.usage.total_tokens == 32


@pytest.mark.asyncio
async def test_openai_compat_stream_split_tool_args_multiple_calls_and_usage_gating() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        events = [
            json.dumps(
                {
                    "id": "cmpl-s1",
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_a",
                                        "type": "function",
                                        "function": {"name": "get_order", "arguments": '{"order'},
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "id": "cmpl-s1",
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": '_code":"TOM-1001"}'},
                                    },
                                    {
                                        "index": 1,
                                        "id": "call_b",
                                        "type": "function",
                                        "function": {
                                            "name": "check_refund_policy",
                                            "arguments": '{"order_code":"TOM-1001"}',
                                        },
                                    },
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "id": "cmpl-s1",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                }
            ),
            json.dumps(
                {
                    "id": "cmpl-s1",
                    "object": "chat.completion.chunk",
                    "choices": [],
                    "usage": {"prompt_tokens": 15, "completion_tokens": 20, "total_tokens": 35},
                }
            ),
            "[DONE]",
        ]
        return _sse_response(events)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatAdapter(
            provider_name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key="fake-groq-key",
            http_client=client,
        )
        chunks = [
            c
            async for c in adapter.stream(
                {"messages": [{"role": "user", "content": "Check order"}]},
                GEMINI_MODEL,
            )
        ]

    # Always requests usage upstream
    assert captured_payloads[0]["stream_options"] == {"include_usage": True}

    # Reconstruct split tool arguments for both tool calls
    args_by_idx: dict[int, str] = {}
    for ch in chunks:
        for choice in ch.data.get("choices") or []:
            for tc in (choice.get("delta") or {}).get("tool_calls") or []:
                idx = tc["index"]
                args_by_idx[idx] = args_by_idx.get(idx, "") + tc["function"]["arguments"]

    assert json.loads(args_by_idx[0]) == {"order_code": "TOM-1001"}
    assert json.loads(args_by_idx[1]) == {"order_code": "TOM-1001"}
    assert chunks[-1].is_usage_only is True
    assert chunks[-1].usage is not None and chunks[-1].usage.total_tokens == 35


@pytest.mark.asyncio
async def test_openai_compat_mid_stream_error_raises_provider_error() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        events = [
            json.dumps(
                {
                    "id": "cmpl-err",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "Hi"}, "finish_reason": None}],
                }
            ),
            json.dumps({"error": {"message": "upstream overloaded"}}),
        ]
        return _sse_response(events)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake-key",
            http_client=client,
        )
        gen = adapter.stream({"messages": [{"role": "user", "content": "Hi"}]}, GEMINI_MODEL)
        first = await anext(gen)
        assert first.data["choices"][0]["delta"]["content"] == "Hi"
        with pytest.raises(ProviderError) as exc_info:
            await anext(gen)
        assert exc_info.value.kind == "stream_error"
        assert "overloaded" in exc_info.value.message


@pytest.mark.asyncio
async def test_openai_compat_client_disconnect_closes_upstream_stream() -> None:
    closed = False

    class TrackingAsyncStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield (
                b'data: {"id":"1","object":"chat.completion.chunk",'
                b'"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":null}]}\n\n'
            )
            yield (
                b'data: {"id":"1","object":"chat.completion.chunk",'
                b'"choices":[{"index":0,"delta":{"content":"b"},"finish_reason":null}]}\n\n'
            )

        async def aclose(self) -> None:
            nonlocal closed
            closed = True

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=TrackingAsyncStream())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake-key",
            http_client=client,
        )
        gen = adapter.stream({"messages": [{"role": "user", "content": "Hi"}]}, GEMINI_MODEL)
        first = await anext(gen)
        assert first.data["choices"][0]["delta"]["content"] == "a"
        assert not closed
        await gen.aclose()
        assert closed


@pytest.mark.asyncio
async def test_openai_compat_error_handling_and_usage_stripping() -> None:
    # 1. HTTP 429 with Retry-After
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                429,
                headers={"Retry-After": "2.5"},
                json={"error": {"message": "rate limited"}},
            )
        )
    ) as client:
        adapter = OpenAICompatAdapter(
            provider_name="groq",
            base_url="https://api.groq.com/openai/v1",
            api_key="fake-key",
            http_client=client,
        )
        with pytest.raises(ProviderError) as err:
            await adapter.complete({"messages": [{"role": "user", "content": "hi"}]}, GEMINI_MODEL)
        assert err.value.kind == "rate_limit"
        assert err.value.retry_after == 2.5

    # 2. Timeout, ConnectError, and invalid JSON on complete()
    for exc_to_raise, expected_kind in (
        (httpx.ReadTimeout("slow"), "timeout"),
        (httpx.ConnectError("refused"), "connection"),
    ):
        def _raise(_r: httpx.Request, e: Exception = exc_to_raise) -> httpx.Response:
            raise e

        async with httpx.AsyncClient(transport=httpx.MockTransport(_raise)) as client:
            adapter = OpenAICompatAdapter(
                provider_name="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key="fake-key",
                http_client=client,
            )
            with pytest.raises(ProviderError) as err:
                await adapter.complete({"messages": [{"role": "user", "content": "hi"}]}, GEMINI_MODEL)
            assert err.value.kind == expected_kind

            with pytest.raises(ProviderError) as serr:
                async for _ in adapter.stream(
                    {"messages": [{"role": "user", "content": "hi"}]}, GEMINI_MODEL
                ):
                    pass
            assert serr.value.kind == expected_kind

    # 3. Invalid JSON on complete() and non-200 + malformed SSE JSON on stream()
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="not-json"))
    ) as client:
        adapter = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake-key",
            http_client=client,
        )
        with pytest.raises(ProviderError) as err:
            await adapter.complete({"messages": [{"role": "user", "content": "hi"}]}, GEMINI_MODEL)
        assert err.value.kind == "server_error"

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="server boom"))
    ) as client:
        adapter = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake-key",
            http_client=client,
        )
        with pytest.raises(ProviderError) as err:
            async for _ in adapter.stream(
                {"messages": [{"role": "user", "content": "hi"}]}, GEMINI_MODEL
            ):
                pass
        assert err.value.kind == "server_error"

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: _sse_response(["{bad-json"]))
    ) as client:
        adapter = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake-key",
            http_client=client,
        )
        with pytest.raises(ProviderError) as err:
            async for _ in adapter.stream(
                {"messages": [{"role": "user", "content": "hi"}]}, GEMINI_MODEL
            ):
                pass
        assert err.value.kind == "stream_error"

    # 4. Usage stripped from non-usage chunk when client did not request include_usage
    events = [
        json.dumps(
            {
                "id": "1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
            }
        ),
        "[DONE]",
    ]
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: _sse_response(events))
    ) as client:
        adapter = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake-key",
            http_client=client,
        )
        chunks = [
            c
            async for c in adapter.stream(
                {"messages": [{"role": "user", "content": "hi"}]}, GEMINI_MODEL
            )
        ]
        assert "usage" not in chunks[0].data
        assert chunks[0].usage is not None and chunks[0].usage.total_tokens == 6
