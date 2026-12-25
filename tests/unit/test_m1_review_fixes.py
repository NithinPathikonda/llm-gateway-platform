"""Regression tests for bugs found while reviewing the gateway API."""

from __future__ import annotations

import ast
import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from control.app import create_control_app
from gateway.app import create_app
from gateway.auth import hash_api_key
from gateway.providers.anthropic import AnthropicAdapter
from gateway.providers.base import ProviderAdapter, ProviderError, StreamChunk
from gateway.providers.openai_compat import OpenAICompatAdapter
from shared.config import Settings
from shared.models import ModelConfig

REPO_ROOT = Path(__file__).resolve().parents[2]
TEST_KEY = "tom_review_test_key_123"
TEST_KEY_HASH = hash_api_key(TEST_KEY)

GEMINI_MODEL = ModelConfig(
    id="gemini-3.5-flash-lite",
    provider="gemini",
    input_usd_per_1m=0.10,
    output_usd_per_1m=0.40,
    quality_rank=2,
    default_ttft_ms=450,
    extra_params={"reasoning_effort": "none"},
)

HAIKU_MODEL = ModelConfig(
    id="claude-haiku-5-5",
    provider="anthropic",
    input_usd_per_1m=0.10,
    output_usd_per_1m=0.50,
    quality_rank=4,
    default_ttft_ms=500,
    extra_params={"thinking": {"type": "disabled"}},
)


class _SimpleRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.store[key] = value
        return True


class _SimpleDB:
    def __init__(self) -> None:
        self.teams: dict[int, dict[str, Any]] = {}
        self.keys: dict[str, dict[str, Any]] = {}

    def acquire(self):
        from contextlib import asynccontextmanager

        db = self

        @asynccontextmanager
        async def _ctx():
            class _Conn:
                @asynccontextmanager
                async def transaction(self):
                    yield

                async def fetchrow(self, _q: str, key_hash: str) -> dict[str, Any] | None:
                    if key_hash != TEST_KEY_HASH:
                        return None
                    return {
                        "key_id": 1,
                        "team_id": 1,
                        "rpm": 60,
                        "revoked_at": None,
                        "team_name": "review-team",
                        "budget_micro_inr": 20_000_000,
                        "token_budget": None,
                        "blocked_topics": [],
                        "cache_enabled": True,
                        "cache_threshold": 0.90,
                        "cache_ttl_s": 3600,
                        "default_route_id": 1,
                    }

                async def fetchval(self, query: str, *args: Any) -> int:
                    if "INSERT INTO teams" in query:
                        db.teams[1] = {"name": args[0], "budget_micro_inr": args[1], "blocked_topics": args[2]}
                    return 1

                async def execute(self, query: str, *args: Any) -> str:
                    if "INSERT INTO api_keys" in query:
                        db.keys[args[1]] = {"rpm": args[3]}
                    return "OK"

            yield _Conn()

        return _ctx()


# --- Bug 1: Truncated streams must raise ProviderError and never send [DONE] ---


@pytest.mark.asyncio
async def test_bug1_openai_compat_truncated_stream_without_done_or_finish_reason() -> None:
    body = (
        'data: {"id":"1","object":"chat.completion.chunk",'
        '"choices":[{"index":0,"delta":{"content":"Half answer"},"finish_reason":null}]}\n\n'
    ).encode("utf-8")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=body))
    ) as client:
        adapter = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake",
            http_client=client,
        )
        gen = adapter.stream({"messages": [{"role": "user", "content": "hi"}]}, GEMINI_MODEL)
        first = await anext(gen)
        assert first.data["choices"][0]["delta"]["content"] == "Half answer"
        with pytest.raises(ProviderError) as exc_info:
            await anext(gen)
        assert exc_info.value.kind == "stream_error"


@pytest.mark.asyncio
async def test_bug1_anthropic_truncated_stream_without_message_stop() -> None:
    body = (
        'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","model":"claude-haiku-5-5","usage":{"input_tokens":5}}}\n\n'
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Half"}}\n\n'
    ).encode("utf-8")

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=body))
    ) as client:
        adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
        gen = adapter.stream({"messages": [{"role": "user", "content": "hi"}]}, HAIKU_MODEL)
        first = await anext(gen)
        assert first.data["choices"][0]["delta"]["content"] == "Half"
        with pytest.raises(ProviderError) as exc_info:
            await anext(gen)
        assert exc_info.value.kind == "stream_error"


@pytest.mark.asyncio
async def test_bug1_gateway_truncated_stream_sends_sse_error_and_no_done() -> None:
    class TruncatingAdapter(ProviderAdapter):
        provider_name = "gemini"

        async def complete(self, request: dict[str, Any], model: ModelConfig):
            raise NotImplementedError

        async def stream(self, request: dict[str, Any], model: ModelConfig) -> AsyncIterator[StreamChunk]:
            yield StreamChunk(
                data={
                    "id": "1",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "Half"}, "finish_reason": None}],
                }
            )
            raise ProviderError("stream_error", provider="gemini", message="truncated")

    app = create_app(
        settings=Settings(),
        db_pool=_SimpleDB(),
        redis_client=_SimpleRedis(),
        providers={"gemini": TruncatingAdapter()},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert resp.status_code == 200
            assert "Half" in resp.text
            assert '"error"' in resp.text
            assert "data: [DONE]" not in resp.text


# --- Bug 2: Role-only / empty chunks buffered until real content; absolute first-token deadline ---


@pytest.mark.asyncio
async def test_bug2_role_only_chunk_then_failure_returns_http_503_not_200() -> None:
    class RoleThenFailAdapter(ProviderAdapter):
        provider_name = "gemini"

        async def complete(self, request: dict[str, Any], model: ModelConfig):
            raise NotImplementedError

        async def stream(self, request: dict[str, Any], model: ModelConfig) -> AsyncIterator[StreamChunk]:
            yield StreamChunk(
                data={
                    "id": "1",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
            )
            yield StreamChunk(
                data={
                    "id": "1",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": None}],
                }
            )
            raise ProviderError("server_error", provider="gemini", status=503, message="failed before content")

    app = create_app(
        settings=Settings(),
        db_pool=_SimpleDB(),
        redis_client=_SimpleRedis(),
        providers={"gemini": RoleThenFailAdapter()},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert resp.status_code == 503
            assert resp.json()["error"]["code"] == "all_providers_failed"


@pytest.mark.asyncio
async def test_bug2_pings_do_not_reset_first_token_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("gateway.providers.anthropic.FIRST_TOKEN_TIMEOUT_S", 0.08)

    class EndlessPingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1"}}\n\n'
            for _ in range(10):
                await asyncio.sleep(0.03)
                yield b'event: ping\ndata: {"type":"ping"}\n\n'

        async def aclose(self) -> None:
            pass

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, stream=EndlessPingStream()))
    ) as client:
        adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
        with pytest.raises(ProviderError) as exc_info:
            async for _ in adapter.stream(
                {"messages": [{"role": "user", "content": "hi"}]}, HAIKU_MODEL
            ):
                pass
        assert exc_info.value.kind == "timeout"


# --- Bug 3: X-Tomato-Overhead-Ms excludes provider wait time ---


@pytest.mark.asyncio
async def test_bug3_overhead_excludes_provider_wait_for_plain_and_streaming() -> None:
    class SlowAdapter(ProviderAdapter):
        provider_name = "gemini"

        async def complete(self, request: dict[str, Any], model: ModelConfig):
            from gateway.providers.base import CompletionResult, Usage

            await asyncio.sleep(0.15)
            return CompletionResult(
                payload={
                    "id": "1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
                usage=Usage(1, 1, 2),
                provider="gemini",
                model=model.id,
            )

        async def stream(self, request: dict[str, Any], model: ModelConfig) -> AsyncIterator[StreamChunk]:
            await asyncio.sleep(0.15)
            yield StreamChunk(
                data={
                    "id": "1",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}],
                }
            )

    app = create_app(
        settings=Settings(),
        db_pool=_SimpleDB(),
        redis_client=_SimpleRedis(),
        providers={"gemini": SlowAdapter()},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            headers = {"Authorization": f"Bearer {TEST_KEY}"}
            r_plain = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_plain.status_code == 200
            assert int(r_plain.headers["X-Tomato-Overhead-Ms"]) < 100

            r_stream = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert r_stream.status_code == 200
            assert int(r_stream.headers["X-Tomato-Overhead-Ms"]) < 100


# --- Bug 4: Non-streaming calls allow up to 90 s read timeout, not 20 s ---


@pytest.mark.asyncio
async def test_bug4_non_streaming_uses_90s_read_timeout() -> None:
    seen_timeouts: list[httpx.Timeout] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts.append(request.extensions["timeout"])
        if "anthropic" in str(request.url):
            return httpx.Response(
                200,
                json={"id": "m1", "model": "claude-haiku-5-5", "stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 1, "output_tokens": 1}},
            )
        return httpx.Response(
            200,
            json={"id": "1", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]},
        )

    from gateway.providers.base import create_provider_http_client

    async with create_provider_http_client(transport=httpx.MockTransport(handler)) as client:
        oa = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake",
            http_client=client,
        )
        an = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
        await oa.complete({"messages": [{"role": "user", "content": "hi"}]}, GEMINI_MODEL)
        await an.complete({"messages": [{"role": "user", "content": "hi"}]}, HAIKU_MODEL)

    assert seen_timeouts[0]["read"] == 90.0
    assert seen_timeouts[1]["read"] == 90.0


# --- Bug 5: Malformed 200 responses and malformed stream events raise ProviderError ---


@pytest.mark.asyncio
async def test_bug5_malformed_200_and_valid_anthropic_refusal() -> None:
    # OpenAI-compat non-object & empty choices
    for bad_body in (["not-an-object"], {}, {"choices": []}, {"choices": ["bad"]}):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r, b=bad_body: httpx.Response(200, json=b))
        ) as client:
            adapter = OpenAICompatAdapter(
                provider_name="gemini",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                api_key="fake",
                http_client=client,
            )
            with pytest.raises(ProviderError):
                await adapter.complete({"messages": [{"role": "user", "content": "hi"}]}, GEMINI_MODEL)

    # Anthropic non-object & empty content without refusal -> ProviderError
    for bad_body in (["list"], {}, {"content": [], "stop_reason": "end_turn"}):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r, b=bad_body: httpx.Response(200, json=b))
        ) as client:
            adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
            with pytest.raises(ProviderError):
                await adapter.complete({"messages": [{"role": "user", "content": "hi"}]}, HAIKU_MODEL)

    # Anthropic valid refusal with empty content -> succeeds with finish_reason="content_filter"
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={
                    "id": "msg_refusal",
                    "model": "claude-haiku-5-5",
                    "stop_reason": "refusal",
                    "content": [],
                    "usage": {"input_tokens": 5, "output_tokens": 0},
                },
            )
        )
    ) as client:
        adapter = AnthropicAdapter(api_key="sk-ant-fake", http_client=client)
        res = await adapter.complete({"messages": [{"role": "user", "content": "hi"}]}, HAIKU_MODEL)
        assert res.payload["choices"][0]["finish_reason"] == "content_filter"


# --- Bug 6: developer role treated as system for every provider ---


@pytest.mark.asyncio
async def test_bug6_developer_role_treated_as_system_for_all_providers() -> None:
    captured_oa: dict[str, Any] = {}
    captured_an: dict[str, Any] = {}

    def oa_handler(req: httpx.Request) -> httpx.Response:
        captured_oa.update(json.loads(req.content.decode()))
        return httpx.Response(
            200,
            json={"id": "1", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]},
        )

    def an_handler(req: httpx.Request) -> httpx.Response:
        captured_an.update(json.loads(req.content.decode()))
        return httpx.Response(
            200,
            json={"id": "m1", "model": "claude-haiku-5-5", "stop_reason": "end_turn", "content": [{"type": "text", "text": "ok"}], "usage": {"input_tokens": 1, "output_tokens": 1}},
        )

    msgs = [
        {"role": "developer", "content": "Follow policy."},
        {"role": "user", "content": "Hi"},
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(oa_handler)) as c1:
        oa = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake",
            http_client=c1,
        )
        await oa.complete({"messages": msgs}, GEMINI_MODEL)
    assert captured_oa["messages"][0]["role"] == "system"

    async with httpx.AsyncClient(transport=httpx.MockTransport(an_handler)) as c2:
        an = AnthropicAdapter(api_key="sk-ant-fake", http_client=c2)
        await an.complete({"messages": msgs}, HAIKU_MODEL)
    assert captured_an["system"] == "Follow policy."
    assert len(captured_an["messages"]) == 1


# --- Bug 7: Proxy preserves multiple Set-Cookie headers & strips Content-Encoding ---


@pytest.mark.asyncio
async def test_bug7_proxy_preserves_multiple_set_cookies_and_strips_content_encoding() -> None:
    import gzip

    def control_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=gzip.compress(b'{"ok":true}'),
            headers=[
                ("content-type", "application/json"),
                ("content-encoding", "gzip"),
                ("set-cookie", "a=1; Path=/"),
                ("set-cookie", "b=2; Path=/; HttpOnly"),
            ],
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(control_handler))
    app = create_app(
        settings=Settings(control_url="http://control.internal:8001"),
        db_pool=_SimpleDB(),
        redis_client=_SimpleRedis(),
        http_client=mock_http,
        providers={},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://public.gateway",
        ) as client:
            resp = await client.get("/api/eval/providers")
            assert resp.status_code == 200
            assert resp.json() == {"ok": True}
            assert resp.headers.get_list("set-cookie") == [
                "a=1; Path=/",
                "b=2; Path=/; HttpOnly",
            ]
            assert "content-encoding" not in resp.headers
    await mock_http.aclose()


# --- Item 8: Eval hook null fields -> defaults; Infinity/NaN/overflow -> 400 ---


@pytest.mark.asyncio
async def test_item8_eval_hook_null_defaults_and_rejects_nan_inf_and_overflow() -> None:
    db = _SimpleDB()
    app = create_control_app(settings=Settings(eval_hooks_enabled=True), db_pool=db)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://control",
        ) as client:
            r_nulls = await client.post(
                "/api/eval/team",
                json={"rpm": None, "budget_inr": None, "blocked_topics": None},
            )
            assert r_nulls.status_code == 200
            assert db.teams[1]["budget_micro_inr"] == 20_000_000

            for bad_raw in (
                b'{"budget_inr": Infinity}',
                b'{"budget_inr": -Infinity}',
                b'{"budget_inr": NaN}',
                b'{"rpm": 999999999999999}',
                b'{"budget_inr": 1e20}',
            ):
                resp = await client.post(
                    "/api/eval/team",
                    content=bad_raw,
                    headers={"content-type": "application/json"},
                )
                assert resp.status_code == 400
                assert resp.json()["error"]["code"] == "invalid_request"


# --- Item 9: control must not import gateway.* ---


def test_item9_control_does_not_import_gateway() -> None:
    for py_file in (REPO_ROOT / "control").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("gateway"), f"{py_file} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("gateway"), f"{py_file} imports {node.module}"
