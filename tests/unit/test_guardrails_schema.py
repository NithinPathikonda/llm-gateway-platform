"""Milestone 4 tests: JSON schema validation, single repair, Groq 400, streaming, budgets & disconnect."""

from __future__ import annotations

import asyncio
import copy
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import fakeredis.aioredis as fakeredis_aio
import httpx
import pytest
from starlette.requests import Request

from gateway.app import create_app
from gateway.breaker import CircuitBreaker
from gateway.budget import BudgetManager, ist_month_info
from gateway.guardrails.schema import validate_client_response_format
from gateway.pipeline import handle_chat_completions
from gateway.providers.base import (
    CompletionResult,
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    Usage,
)
from gateway.providers.openai_compat import OpenAICompatAdapter
from gateway.usage import calculate_cost_micro_inr
from shared.config import Settings
from shared.models import ModelConfig, get_model_registry
from shared.schemas import APIError, ChatCompletionRequest
from shared.security import hash_api_key

TEST_KEY = "tom_m4_schema_key"

ORDER_SCHEMA_RF: dict[str, Any] = {
    "type": "json_schema",
    "json_schema": {
        "name": "order_status",
        "schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "refund_eligible": {"type": "boolean"},
            },
            "required": ["order_id", "refund_eligible"],
            "additionalProperties": False,
        },
    },
}


class _FakeDB:
    def __init__(self, row: dict[str, Any]) -> None:
        self._row = row

    @asynccontextmanager
    async def acquire(self):
        row = self._row

        class _Conn:
            async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
                if "FROM traces" in query:
                    return {"total_inr": 0, "total_tok": 0}
                if args and args[0] == hash_api_key(TEST_KEY):
                    return row
                return None

        yield _Conn()


def _key_row(
    *,
    team_id: int = 30,
    budget_micro_inr: int = 20_000_000,
    token_budget: int | None = None,
) -> dict[str, Any]:
    return {
        "key_id": team_id,
        "team_id": team_id,
        "rpm": 60,
        "revoked_at": None,
        "team_name": f"schema-team-{team_id}",
        "budget_micro_inr": budget_micro_inr,
        "token_budget": token_budget,
        "blocked_topics": [],
        "cache_enabled": False,
        "cache_threshold": 0.90,
        "cache_ttl_s": 3600,
        "default_route_id": 1,
        "routes": [{"id": 1, "name": "default", "policy": "cheapest", "allowed_models": None}],
    }


class _SchemaMockAdapter(ProviderAdapter):
    """Flexible fake provider for plain and streaming schema tests."""

    def __init__(
        self,
        provider_name: str,
        outcomes: list[str | ProviderError | list[str]],
        *,
        usage_per_call: tuple[int, int] = (20, 10),
        chunk_delay_s: float = 0.0,
    ) -> None:
        self.provider_name = provider_name
        self._outcomes = list(outcomes)
        self._usage_per_call = usage_per_call
        self._chunk_delay_s = chunk_delay_s
        self.calls: list[dict[str, Any]] = []
        self.stream_closed = False

    async def complete(self, request: dict[str, Any], model: ModelConfig) -> CompletionResult:
        self.calls.append({"mode": "complete", "request": copy.deepcopy(request), "model": model.id})
        item = self._outcomes.pop(0)
        if isinstance(item, ProviderError):
            raise item
        text = "".join(item) if isinstance(item, list) else item
        p_tok, c_tok = self._usage_per_call
        usage = Usage(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=p_tok + c_tok)
        return CompletionResult(
            payload={
                "id": "chatcmpl-schema",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model.id,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
            },
            usage=usage,
            provider=self.provider_name,
            model=model.id,
        )

    async def stream(self, request: dict[str, Any], model: ModelConfig) -> AsyncIterator[StreamChunk]:
        self.calls.append({"mode": "stream", "request": copy.deepcopy(request), "model": model.id})
        self.stream_closed = False
        item = self._outcomes.pop(0)
        if isinstance(item, ProviderError):
            self.stream_closed = True
            raise item
        pieces = item if isinstance(item, list) else [item]
        p_tok, c_tok = self._usage_per_call
        cid = "chatcmpl-schema-stream"
        created = int(time.time())
        try:
            for idx, piece in enumerate(pieces):
                if self._chunk_delay_s > 0:
                    await asyncio.sleep(self._chunk_delay_s)
                delta: dict[str, Any] = {"content": piece}
                if idx == 0:
                    delta["role"] = "assistant"
                yield StreamChunk(
                    data={
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model.id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                )
            yield StreamChunk(
                data={
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model.id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )
            usage = Usage(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=p_tok + c_tok)
            yield StreamChunk(
                data={
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model.id,
                    "choices": [],
                    "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
                },
                is_usage_only=True,
                usage=usage,
            )
        finally:
            self.stream_closed = True


def test_bad_client_schema_and_remote_ref_rejected_without_network() -> None:
    # Bad schema syntax
    with pytest.raises(APIError) as exc1:
        validate_client_response_format(
            {"type": "json_schema", "json_schema": {"name": "bad", "schema": {"type": "not_a_type"}}}
        )
    assert exc1.value.status_code == 400
    assert exc1.value.code == "invalid_request"

    # Remote $ref is NEVER fetched and returns 400
    with pytest.raises(APIError) as exc2:
        validate_client_response_format(
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "remote",
                    "schema": {"$ref": "https://127.0.0.1:1/never-fetch.json"},
                },
            }
        )
    assert exc2.value.status_code == 400
    assert exc2.value.code == "invalid_request"

    # Unresolvable local $ref returns 400
    with pytest.raises(APIError) as exc3:
        validate_client_response_format(
            {
                "type": "json_schema",
                "json_schema": {
                    "name": "missing_local",
                    "schema": {"$ref": "#/$defs/DoesNotExist"},
                },
            }
        )
    assert exc3.value.status_code == 400

    # Valid local $ref works
    spec = validate_client_response_format(
        {
            "type": "json_schema",
            "json_schema": {
                "name": "valid_local",
                "schema": {
                    "$defs": {"Item": {"type": "string"}},
                    "type": "object",
                    "properties": {"item": {"$ref": "#/$defs/Item"}},
                    "required": ["item"],
                },
            },
        }
    )
    assert spec is not None and spec.mode == "json_schema"


@pytest.mark.asyncio
async def test_schema_valid_fenced_repaired_and_422_after_two_failures() -> None:
    # 1. Valid first time (1 call)
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    groq = _SchemaMockAdapter("groq", ['{"order_id": "TOM-1001", "refund_eligible": true}'])
    app = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(team_id=31)),
        redis_client=redis,
        providers={"groq": groq},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "response_format": ORDER_SCHEMA_RF},
            )
            assert r.status_code == 200
            assert len(groq.calls) == 1
            assert json.loads(r.json()["choices"][0]["message"]["content"])["order_id"] == "TOM-1001"

            # Bad client schema -> 400 with 0 provider calls
            r_bad = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "hi"}],
                    "response_format": {"type": "json_schema", "json_schema": {"name": "bad", "schema": {"type": 123}}},
                },
            )
            assert r_bad.status_code == 400
            assert r_bad.json()["error"]["code"] == "invalid_request"
            assert len(groq.calls) == 1

    # 2. Fenced JSON cleaned and returned without fences
    redis2 = fakeredis_aio.FakeRedis(decode_responses=True)
    groq_fenced = _SchemaMockAdapter("groq", ['```json\n{"order_id": "TOM-1002", "refund_eligible": false}\n```'])
    app2 = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(team_id=32)),
        redis_client=redis2,
        providers={"groq": groq_fenced},
    )
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://test") as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "response_format": ORDER_SCHEMA_RF},
            )
            assert r.status_code == 200
            content = r.json()["choices"][0]["message"]["content"]
            assert not content.startswith("```")
            assert json.loads(content) == {"order_id": "TOM-1002", "refund_eligible": False}

    # 3. Repaired once: combined usage, headers from final call, repair prompt includes error
    redis3 = fakeredis_aio.FakeRedis(decode_responses=True)
    groq_repair = _SchemaMockAdapter(
        "groq",
        [
            '{"order_id": "TOM-1003"}',  # missing required refund_eligible
            '{"order_id": "TOM-1003", "refund_eligible": true}',
        ],
        usage_per_call=(20, 10),
    )
    app3 = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(team_id=33)),
        redis_client=redis3,
        providers={"groq": groq_repair},
    )
    async with app3.router.lifespan_context(app3):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app3), base_url="http://test") as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "response_format": ORDER_SCHEMA_RF},
            )
            assert r.status_code == 200
            assert len(groq_repair.calls) == 2
            assert r.json()["usage"] == {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60}
            repair_msgs = groq_repair.calls[1]["request"]["messages"]
            assert any("refund_eligible" in str(m.get("content")) for m in repair_msgs)

    # 4. Fails twice -> 422 schema_validation_failed with EXACTLY 2 calls and no open reservations
    redis4 = fakeredis_aio.FakeRedis(decode_responses=True)
    groq_bad2 = _SchemaMockAdapter("groq", ["not json", '{"wrong": 1}', '{"order_id": "TOM-1", "refund_eligible": true}'])
    app4 = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(team_id=34)),
        redis_client=redis4,
        providers={"groq": groq_bad2},
    )
    async with app4.router.lifespan_context(app4):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app4), base_url="http://test") as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "response_format": ORDER_SCHEMA_RF},
            )
            assert r.status_code == 422
            assert r.json()["error"]["code"] == "schema_validation_failed"
            assert len(groq_bad2.calls) == 2

    yyyymm = ist_month_info(int(time.time() * 1000))[0]
    assert await redis4.hlen(f"bud:34:{yyyymm}:res") == 0


@pytest.mark.asyncio
async def test_groq_json_validate_failed_triggers_repair_not_400() -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Failed to generate JSON",
                        "type": "invalid_request_error",
                        "code": "json_validate_failed",
                        "failed_generation": '{"order_id": 123}',
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-groq-ok",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "openai/gpt-oss-20b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"order_id": "TOM-1009", "refund_eligible": true}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 15, "completion_tokens": 8, "total_tokens": 23},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    groq_adapter = OpenAICompatAdapter(
        provider_name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key="test-key",
        http_client=http_client,
    )
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    app = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(team_id=35)),
        redis_client=redis,
        http_client=http_client,
        providers={"groq": groq_adapter},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}], "response_format": ORDER_SCHEMA_RF},
            )
            assert r.status_code == 200
            assert call_count == 2
            assert json.loads(r.json()["choices"][0]["message"]["content"])["order_id"] == "TOM-1009"
    await http_client.aclose()


@pytest.mark.asyncio
async def test_streaming_schema_repaired_sse_and_real_422() -> None:
    # 1. Repaired stream -> valid SSE with finish chunk, combined usage chunk, and [DONE]
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    groq = _SchemaMockAdapter(
        "groq",
        [
            ["{bad ", "json"],
            ['```json\n{"order_id": "TOM-1004", ', '"refund_eligible": true}\n```'],
        ],
        usage_per_call=(15, 7),
    )
    app = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(team_id=36)),
        redis_client=redis,
        providers={"groq": groq},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={
                    "model": "auto",
                    "stream": True,
                    "stream_options": {"include_usage": True},
                    "messages": [{"role": "user", "content": "hi"}],
                    "response_format": ORDER_SCHEMA_RF,
                },
            )
            assert r.status_code == 200
            assert r.headers["x-tomato-provider"] == "groq"
            events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
            assert events[-1] == "[DONE]"
            parsed_events = [json.loads(e) for e in events[:-1]]
            assert json.loads(parsed_events[0]["choices"][0]["delta"]["content"]) == {
                "order_id": "TOM-1004",
                "refund_eligible": True,
            }
            assert parsed_events[1]["choices"][0]["finish_reason"] == "stop"
            assert parsed_events[2]["usage"] == {"prompt_tokens": 30, "completion_tokens": 14, "total_tokens": 44}

    # 2. Both stream attempts invalid -> real HTTP 422 before HTTP 200
    redis2 = fakeredis_aio.FakeRedis(decode_responses=True)
    groq_bad = _SchemaMockAdapter("groq", [["bad1"], ["bad2"]])
    app2 = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(team_id=37)),
        redis_client=redis2,
        providers={"groq": groq_bad},
    )
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://test") as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={
                    "model": "auto",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                    "response_format": ORDER_SCHEMA_RF,
                },
            )
            assert r.status_code == 422
            assert r.json()["error"]["code"] == "schema_validation_failed"


@pytest.mark.asyncio
async def test_schema_repair_charges_both_calls_and_refuses_when_budget_too_small() -> None:
    registry = get_model_registry()
    groq_20b = registry.get_model("openai/gpt-oss-20b")
    assert groq_20b is not None

    # 1. Both calls charged accurately and no open reservations left
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    groq = _SchemaMockAdapter(
        "groq",
        ["not json", '{"order_id": "TOM-1005", "refund_eligible": false}'],
        usage_per_call=(50, 25),
    )
    app = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(team_id=38, budget_micro_inr=20_000_000)),
        redis_client=redis,
        providers={"groq": groq},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={
                    "model": "openai/gpt-oss-20b",
                    "max_tokens": 100,
                    "messages": [{"role": "user", "content": "check"}],
                    "response_format": ORDER_SCHEMA_RF,
                },
            )
            assert r.status_code == 200

    yyyymm = ist_month_info(int(time.time() * 1000))[0]
    expected_one = calculate_cost_micro_inr(50, 25, groq_20b, 90)
    assert int(await redis.get(f"bud:38:{yyyymm}:inr")) == expected_one * 2
    assert int(await redis.get(f"bud:38:{yyyymm}:tok")) == 150
    assert await redis.hlen(f"bud:38:{yyyymm}:res") == 0

    # 2. Budget enough for call 1, too small for repair call -> 429 budget_exceeded, call 1 settled, 0 open res
    redis2 = fakeredis_aio.FakeRedis(decode_responses=True)
    groq_120b = registry.get_model("openai/gpt-oss-120b")
    assert groq_120b is not None
    # Reservation is priced at the most expensive usable candidate (groq 120b).
    # Give enough budget for call 1's reservation, and make call 1's actual spend consume
    # most of it so the larger repair reservation cannot fit.
    first_reserve = calculate_cost_micro_inr(550, 50, groq_120b, 90)
    groq_small2 = _SchemaMockAdapter("groq", ["invalid"], usage_per_call=(500, 100))
    app2 = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(team_id=39, budget_micro_inr=first_reserve)),
        redis_client=redis2,
        providers={"groq": groq_small2},
    )
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://test") as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={
                    "model": "openai/gpt-oss-20b",
                    "max_tokens": 50,
                    "messages": [{"role": "user", "content": "hi"}],
                    "response_format": ORDER_SCHEMA_RF,
                },
            )
            assert r.status_code == 429
            assert r.json()["error"]["code"] == "budget_exceeded"
            assert len(groq_small2.calls) == 1

    assert await redis2.hlen(f"bud:39:{yyyymm}:res") == 0
    assert int(await redis2.get(f"bud:39:{yyyymm}:inr")) > 0


@pytest.mark.asyncio
async def test_client_disconnect_during_schema_stream_settles_and_closes_provider() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    groq = _SchemaMockAdapter(
        "groq",
        [['{"order_id": ', '"TOM-1006", ', '"refund_eligible": true}']],
        chunk_delay_s=0.02,
    )
    budget = BudgetManager(redis, db_pool=_FakeDB(_key_row(team_id=40)))
    breaker = CircuitBreaker(redis)
    bg_tasks: set[asyncio.Task[Any]] = set()

    # Fake Request whose is_disconnected() becomes True after the first chunk.
    disconnect_checks = 0

    class _DisconnectingRequest:
        headers = httpx.Headers({})

        async def is_disconnected(self) -> bool:
            nonlocal disconnect_checks
            disconnect_checks += 1
            return disconnect_checks >= 2

    from gateway.auth import AuthContext, RouteConfig

    auth_ctx = AuthContext(
        key_id=40,
        team_id=40,
        team_name="disconnect-team",
        rpm=60,
        budget_micro_inr=20_000_000,
        token_budget=None,
        blocked_topics=[],
        cache_enabled=False,
        cache_threshold=0.90,
        cache_ttl_s=3600,
        default_route_id=1,
        routes=[RouteConfig(id=1, name="default", policy="cheapest", allowed_models=None)],
    )
    body = ChatCompletionRequest(
        model="openai/gpt-oss-20b",
        stream=True,
        messages=[{"role": "user", "content": "Check order"}],
        response_format=ORDER_SCHEMA_RF,
    )

    resp = await handle_chat_completions(
        raw_request=_DisconnectingRequest(),  # type: ignore[arg-type]
        body=body,
        auth_ctx=auth_ctx,
        registry=get_model_registry(),
        adapters={"groq": groq},
        redis_client=redis,
        breaker=breaker,
        budget_manager=budget,
        background_tasks=bg_tasks,
    )
    if bg_tasks:
        await asyncio.gather(*list(bg_tasks), return_exceptions=True)

    assert resp.status_code == 499
    assert groq.stream_closed is True

    yyyymm = ist_month_info(int(time.time() * 1000))[0]
    assert await redis.hlen(f"bud:40:{yyyymm}:res") == 0
    assert int(await redis.get(f"bud:40:{yyyymm}:tok")) > 0


@pytest.mark.asyncio
async def test_json_object_mode_and_tool_calls_skip_schema_validation() -> None:
    # 1. json_object rejects array and repairs to object
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    groq = _SchemaMockAdapter("groq", ["[1, 2, 3]", '{"ok": true}'])
    app = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(team_id=41)),
        redis_client=redis,
        providers={"groq": groq},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "return json"}],
                    "response_format": {"type": "json_object"},
                },
            )
            assert r.status_code == 200
            assert len(groq.calls) == 2
            assert json.loads(r.json()["choices"][0]["message"]["content"]) == {"ok": True}

    # 2. Tool calls skip schema validation (no repair call)
    from gateway.providers.mock import MockProviderAdapter

    redis2 = fakeredis_aio.FakeRedis(decode_responses=True)
    groq_tc = MockProviderAdapter(
        provider_name="groq",
        tool_calls=[
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_order", "arguments": '{"order_id": "TOM-1001"}'},
            }
        ],
    )
    app2 = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(team_id=42)),
        redis_client=redis2,
        providers={"groq": groq_tc},
    )
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app2), base_url="http://test") as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "check order"}],
                    "response_format": ORDER_SCHEMA_RF,
                },
            )
            assert r.status_code == 200
            assert len(groq_tc.calls) == 1
            assert r.json()["choices"][0]["finish_reason"] == "tool_calls"

