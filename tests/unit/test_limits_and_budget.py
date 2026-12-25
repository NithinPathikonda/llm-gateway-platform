"""Milestone 3 tests: rate limits, budgets, token accounting, IST months, daily cap, Redis fallback.

All tests run real Lua scripts through fakeredis[lua] with a controllable clock and no real sleeps.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import fakeredis.aioredis as fakeredis_aio
import httpx
import pytest
from redis.asyncio import BlockingConnectionPool

from gateway.app import create_app
from gateway.breaker import CircuitBreaker
import gateway.budget as budget_module
from gateway.budget import BudgetManager, ist_month_info
from gateway.limits import RateLimiter
from gateway.providers.base import (
    CompletionResult,
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    Usage,
)
from gateway.providers.mock import MockProviderAdapter
from gateway.pipeline import _accumulate_stream_chunk
from gateway.usage import (
    calculate_cost_micro_inr,
    estimate_output_tokens,
    estimate_text_tokens,
    reserve_input_tokens_upper_bound,
    resolve_output_cap,
)
from shared.config import Settings
from shared.models import ModelConfig, get_model_registry
from shared.redis import create_redis_client
from shared.schemas import APIError
from shared.security import hash_api_key

IST = ZoneInfo("Asia/Kolkata")
KEY_1 = "tom_m3_key_1"
KEY_2 = "tom_m3_key_2"


class FakeClock:
    def __init__(self, start_ms: int = 1_798_161_000_000) -> None:
        self.now_ms = start_ms

    def __call__(self) -> int:
        return self.now_ms

    def advance_s(self, seconds: float) -> None:
        self.now_ms += int(seconds * 1000)


class FakeBudgetDB:
    """In-memory DB supporting auth lookups and traces SUM rebuild queries."""

    def __init__(
        self,
        keys_map: dict[str, dict[str, Any]],
        *,
        traces_total_inr: int = 0,
        traces_total_tok: int = 0,
    ) -> None:
        self._by_hash = {hash_api_key(k): v for k, v in keys_map.items()}
        self.traces_total_inr = traces_total_inr
        self.traces_total_tok = traces_total_tok
        self.trace_rebuild_queries = 0

    @asynccontextmanager
    async def acquire(self):
        db = self

        class _Conn:
            async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
                if "FROM traces" in query:
                    db.trace_rebuild_queries += 1
                    return {
                        "total_inr": db.traces_total_inr,
                        "total_tok": db.traces_total_tok,
                    }
                return db._by_hash.get(args[0])

        yield _Conn()


def _key_row(
    *,
    key_id: int = 1,
    team_id: int = 1,
    rpm: int = 60,
    budget_micro_inr: int = 20_000_000,
    token_budget: int | None = None,
    routes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "key_id": key_id,
        "team_id": team_id,
        "rpm": rpm,
        "revoked_at": None,
        "team_name": f"team-{team_id}",
        "budget_micro_inr": budget_micro_inr,
        "token_budget": token_budget,
        "blocked_topics": [],
        "cache_enabled": True,
        "cache_threshold": 0.95,
        "cache_ttl_s": 3600,
        "default_route_id": 1,
        "routes": routes
        if routes is not None
        else [{"id": 1, "name": "default", "policy": "cheapest", "allowed_models": None}],
    }


async def _no_sleep(_s: float) -> None:
    return None


async def _drain_bg(app: Any) -> None:
    if app.state.background_tasks:
        await asyncio.gather(*list(app.state.background_tasks), return_exceptions=True)


# --- 1. rpm 3: calls 1-3 return 200, 4th is 429 with Retry-After, succeeds after window; 2 keys isolated ---


@pytest.mark.asyncio
async def test_01_rpm_3_limit_retry_after_window_and_key_isolation() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    db = FakeBudgetDB(
        {
            KEY_1: _key_row(key_id=1, team_id=1, rpm=3),
            KEY_2: _key_row(key_id=2, team_id=2, rpm=3),
        }
    )
    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": MockProviderAdapter(provider_name="gemini", reply_text="ok")},
        breaker=CircuitBreaker(redis, clock_ms=clock),
        rate_limiter=RateLimiter(redis, clock_ms=clock),
        budget_manager=BudgetManager(redis, db_pool=db, clock_ms=clock),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            for i in range(3):
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {KEY_1}"},
                    json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
                )
                assert r.status_code == 200
                if i == 0:
                    clock.advance_s(10)

            # 4th call at t=10s: oldest call was at t=0s, expires in 50s -> Retry-After=50
            r4 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            )
            assert r4.status_code == 429
            assert r4.json()["error"]["code"] == "rate_limit_exceeded"
            assert "3/3" in r4.json()["error"]["message"]
            assert int(r4.headers["Retry-After"]) == 50

            # KEY_2 is completely unaffected by KEY_1
            r_other = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_2}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            )
            assert r_other.status_code == 200

            # Advance past 60s from oldest call -> KEY_1 succeeds again
            clock.advance_s(51)
            r5 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            )
            assert r5.status_code == 200
    await redis.aclose()


# --- 2. 20 parallel calls with rpm 5: exactly 5 succeed ---


@pytest.mark.asyncio
async def test_02_twenty_parallel_calls_with_rpm_5_exactly_5_succeed() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    db = FakeBudgetDB({KEY_1: _key_row(key_id=1, team_id=1, rpm=5)})
    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": MockProviderAdapter(provider_name="gemini", reply_text="ok")},
        breaker=CircuitBreaker(redis, clock_ms=clock),
        rate_limiter=RateLimiter(redis, clock_ms=clock),
        budget_manager=BudgetManager(redis, db_pool=db, clock_ms=clock),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            responses = await asyncio.gather(
                *(
                    client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": f"Bearer {KEY_1}"},
                        json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
                    )
                    for _ in range(20)
                )
            )
            ok_count = sum(1 for r in responses if r.status_code == 200)
            rl_count = sum(1 for r in responses if r.status_code == 429)
            assert ok_count == 5
            assert rl_count == 15
    await redis.aclose()


# --- 3. Tiny budget returns 429 with required message, provider not called ---


@pytest.mark.asyncio
async def test_03_tiny_budget_returns_429_and_provider_not_called() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    db = FakeBudgetDB({KEY_1: _key_row(key_id=1, team_id=1, budget_micro_inr=10)})  # 0.00001 INR
    gemini = MockProviderAdapter(provider_name="gemini", reply_text="should-not-run")
    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": gemini},
        breaker=CircuitBreaker(redis, clock_ms=clock),
        rate_limiter=RateLimiter(redis, clock_ms=clock),
        budget_manager=BudgetManager(redis, db_pool=db, clock_ms=clock),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            )
            assert r.status_code == 429
            err = r.json()["error"]
            assert err["code"] == "budget_exceeded"
            assert "limit" in err["message"]
            assert "used" in err["message"]
            assert "needs" in err["message"]
            assert "IST" in err["message"]
            assert len(gemini.calls) == 0
    await redis.aclose()


# --- 4 & 5. 50 parallel held-open calls cannot overspend rupee budget or token budget ---


@pytest.mark.asyncio
async def test_04_and_05_fifty_parallel_calls_cannot_overspend_rupee_or_token_budget() -> None:
    registry = get_model_registry()
    gem_model = registry.get_model("gemini-3.5-flash-lite")
    assert gem_model is not None

    req_body = {
        "model": "gemini-3.5-flash-lite",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 100,
    }
    in_bound = reserve_input_tokens_upper_bound(req_body)
    per_req_inr = calculate_cost_micro_inr(in_bound, 100, gem_model, 90)
    per_req_tok = in_bound + 100

    class GateAdapter(ProviderAdapter):
        provider_name = "gemini"

        def __init__(self, expected_n: int) -> None:
            self.expected_n = expected_n
            self.reached = 0
            self.all_entered = asyncio.Event()
            self.release = asyncio.Event()

        async def complete(self, request: dict[str, Any], model: ModelConfig) -> CompletionResult:
            self.reached += 1
            if self.reached >= self.expected_n:
                self.all_entered.set()
            await self.release.wait()
            return CompletionResult(
                payload={
                    "id": "1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
                usage=Usage(20, 10, 30),
                provider="gemini",
                model=model.id,
            )

        async def stream(self, request: dict[str, Any], model: ModelConfig) -> AsyncIterator[StreamChunk]:
            raise NotImplementedError
            yield  # pragma: no cover

    # Part A: Rupee budget for exactly N=5 reservations
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    yyyymm = ist_month_info(clock())[0]
    rupee_limit = per_req_inr * 5 + (per_req_inr // 2)
    db = FakeBudgetDB({KEY_1: _key_row(key_id=1, team_id=1, rpm=100, budget_micro_inr=rupee_limit, token_budget=None)})
    gate = GateAdapter(expected_n=5)
    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": gate},
        breaker=CircuitBreaker(redis, clock_ms=clock),
        rate_limiter=RateLimiter(redis, clock_ms=clock),
        budget_manager=BudgetManager(redis, db_pool=db, clock_ms=clock),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            tasks = [
                asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": f"Bearer {KEY_1}"},
                        json=req_body,
                    )
                )
                for _ in range(50)
            ]
            await asyncio.wait_for(gate.all_entered.wait(), timeout=2.0)
            await asyncio.sleep(0.02)
            assert gate.reached == 5
            gate.release.set()
            resps = await asyncio.gather(*tasks)
            await _drain_bg(app)

    assert sum(1 for r in resps if r.status_code == 200) == 5
    assert sum(1 for r in resps if r.status_code == 429) == 45
    settled_inr = int(await redis.get(f"bud:1:{yyyymm}:inr"))
    assert 0 < settled_inr <= rupee_limit
    await redis.aclose()

    # Part B: Token budget for exactly N=4 reservations
    redis2 = fakeredis_aio.FakeRedis(decode_responses=True)
    tok_limit = per_req_tok * 4 + (per_req_tok // 2)
    db2 = FakeBudgetDB({KEY_1: _key_row(key_id=1, team_id=1, rpm=100, budget_micro_inr=999_999_999, token_budget=tok_limit)})
    gate2 = GateAdapter(expected_n=4)
    app2 = create_app(
        settings=Settings(),
        db_pool=db2,
        redis_client=redis2,
        providers={"gemini": gate2},
        breaker=CircuitBreaker(redis2, clock_ms=clock),
        rate_limiter=RateLimiter(redis2, clock_ms=clock),
        budget_manager=BudgetManager(redis2, db_pool=db2, clock_ms=clock),
        sleep_fn=_no_sleep,
    )
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://test"
        ) as client:
            tasks2 = [
                asyncio.create_task(
                    client.post(
                        "/v1/chat/completions",
                        headers={"Authorization": f"Bearer {KEY_1}"},
                        json=req_body,
                    )
                )
                for _ in range(50)
            ]
            await asyncio.wait_for(gate2.all_entered.wait(), timeout=2.0)
            await asyncio.sleep(0.02)
            assert gate2.reached == 4
            gate2.release.set()
            resps2 = await asyncio.gather(*tasks2)
            await _drain_bg(app2)

    assert sum(1 for r in resps2 if r.status_code == 200) == 4
    assert sum(1 for r in resps2 if r.status_code == 429 and r.json()["error"]["code"] == "token_budget_exceeded") == 46
    settled_tok = int(await redis2.get(f"bud:1:{yyyymm}:tok"))
    assert settled_tok == 4 * 30
    assert settled_tok <= tok_limit
    await redis2.aclose()


# --- 6, 7, 8. Settled tokens equal provider usage (plain/stream/Gemini cumulative), estimation, exact Decimal cost ---


@pytest.mark.asyncio
async def test_06_07_08_usage_accounting_estimation_and_exact_decimal_cost() -> None:
    # 8. Hand-calculated exact Decimal cost (rounded up once at the end)
    # gemini-3.5-flash-lite: in=$0.30/1M, out=$2.50/1M, USD_INR=90
    # 13 in + 7 out => (13*0.30 + 7*2.50) * 90 = (3.9 + 17.5) * 90 = 21.4 * 90 = 1926 micro-INR
    # 1 in + 0 out on $0.17/1M * 90 => 15.3 -> rounds UP once to 16 micro-INR
    registry = get_model_registry()
    gem = registry.get_model("gemini-3.5-flash-lite")
    groq20 = registry.get_model("openai/gpt-oss-20b")
    assert gem is not None and groq20 is not None
    assert calculate_cost_micro_inr(13, 7, gem, 90) == 1926
    assert calculate_cost_micro_inr(1, 0, groq20, 90) == 16

    # 7. Token estimation: 1 per 4 ASCII chars, 1 per non-ASCII (Hindi), plus tool-call args
    assert estimate_text_tokens("abcdefgh") == 2
    assert estimate_text_tokens("नमस्ते") == 6  # 6 Devanagari code points
    assert estimate_output_tokens("ok", [{"function": {"name": "get_order", "arguments": '{"id":"TOM-1"}'}}]) > 1

    # 6. Gemini-style stream with cumulative usage on EVERY chunk: uses LAST usage, never sums
    class GeminiCumulativeAdapter(ProviderAdapter):
        provider_name = "gemini"

        async def complete(self, request: dict[str, Any], model: ModelConfig) -> CompletionResult:
            return CompletionResult(
                payload={
                    "id": "1",
                    "object": "chat.completion",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "plain"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125},
                },
                usage=Usage(100, 25, 125),
                provider="gemini",
                model=model.id,
            )

        async def stream(self, request: dict[str, Any], model: ModelConfig) -> AsyncIterator[StreamChunk]:
            # Chunk 1 reports cumulative 10/5, Chunk 2 reports cumulative 10/12 (NOT 10/17!)
            yield StreamChunk(
                data={"id": "s", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "hello "}, "finish_reason": None}]},
                usage=Usage(10, 5, 15),
            )
            yield StreamChunk(
                data={"id": "s", "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "world"}, "finish_reason": "stop"}]},
                usage=Usage(10, 12, 22),
            )

    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    yyyymm = ist_month_info(clock())[0]
    db = FakeBudgetDB({KEY_1: _key_row(key_id=1, team_id=1)})
    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": GeminiCumulativeAdapter()},
        breaker=CircuitBreaker(redis, clock_ms=clock),
        rate_limiter=RateLimiter(redis, clock_ms=clock),
        budget_manager=BudgetManager(redis, db_pool=db, clock_ms=clock),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            r_plain = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32},
            )
            assert r_plain.status_code == 200
            r_stream = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "stream": True},
            )
            assert r_stream.status_code == 200
            await _drain_bg(app)

    # Settled tokens = 125 (plain) + 22 (LAST stream usage, NOT 15+22) = 147
    assert int(await redis.get(f"bud:1:{yyyymm}:tok")) == 147
    await redis.aclose()


# --- 9 & 10. Settle/release on all failure modes, double-settle charges once, expired reservation ---


@pytest.mark.asyncio
async def test_09_and_10_settlement_on_errors_disconnect_cancel_double_settle_and_expiry() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    yyyymm = ist_month_info(clock())[0]
    db = FakeBudgetDB({KEY_1: _key_row(key_id=1, team_id=1)})
    bm = BudgetManager(redis, db_pool=db, clock_ms=clock)

    # 10a. Settling twice charges once
    res = await bm.reserve_team_budget(
        team_id=1, budget_micro_inr=10_000_000, token_budget=None, reserve_inr=5000, reserve_tok=100
    )
    await bm.settle(res, actual_inr=1200, actual_tok=40)
    # Bypass local settled flag to prove Lua script itself is idempotent too
    res.settled = False
    await bm.settle(res, actual_inr=1200, actual_tok=40)
    assert int(await redis.get(f"bud:1:{yyyymm}:inr")) == 1200
    assert int(await redis.get(f"bud:1:{yyyymm}:tok")) == 40

    # 10b. Expired reservation (> 5 min) stops counting
    _leaked = await bm.reserve_team_budget(
        team_id=1, budget_micro_inr=10_000_000, token_budget=None, reserve_inr=9_000_000, reserve_tok=100
    )
    # Before 5 min, another 2M reservation fails
    with pytest.raises(Exception) as exc_info:
        await bm.reserve_team_budget(
            team_id=1, budget_micro_inr=10_000_000, token_budget=None, reserve_inr=2_000_000, reserve_tok=100
        )
    assert getattr(exc_info.value, "status_code", None) == 429
    # Advance 5 min + 1 s -> leaked reservation expires and 2M succeeds
    clock.advance_s(301)
    res2 = await bm.reserve_team_budget(
        team_id=1, budget_micro_inr=10_000_000, token_budget=None, reserve_inr=2_000_000, reserve_tok=100
    )
    await bm.settle(res2, actual_inr=0, actual_tok=0)

    # 9. Failure modes release reservations: 400, 503 all-failed, cancelled plain, mid-stream error
    for provider_err in (
        ProviderError("bad_request", provider="gemini", status=400, message="bad"),
        ProviderError("server_error", provider="gemini", status=503, message="down"),
    ):
        app = create_app(
            settings=Settings(),
            db_pool=db,
            redis_client=redis,
            providers={"gemini": MockProviderAdapter(provider_name="gemini", error_before_first_chunk=provider_err)},
            breaker=CircuitBreaker(redis, clock_ms=clock),
            rate_limiter=RateLimiter(redis, clock_ms=clock),
            budget_manager=bm,
            sleep_fn=_no_sleep,
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {KEY_1}"},
                    json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
                )
                await _drain_bg(app)
        assert await redis.hlen(f"bud:1:{yyyymm}:res") == 0

    # Mid-stream error charges for text received so far (> 0 tokens) and clears reservation
    before_tok = int(await redis.get(f"bud:1:{yyyymm}:tok"))
    app_mid = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={
            "gemini": MockProviderAdapter(
                provider_name="gemini",
                stream_chunks=["Hello world from partial stream", "never-sent"],
                error_after_first_chunk=ProviderError("stream_error", provider="gemini", message="cut"),
            )
        },
        breaker=CircuitBreaker(redis, clock_ms=clock),
        rate_limiter=RateLimiter(redis, clock_ms=clock),
        budget_manager=bm,
        sleep_fn=_no_sleep,
    )
    async with app_mid.router.lifespan_context(app_mid):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_mid), base_url="http://test"
        ) as client:
            r = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "stream": True},
            )
            assert r.status_code == 200
            await _drain_bg(app_mid)
    assert await redis.hlen(f"bud:1:{yyyymm}:res") == 0
    assert int(await redis.get(f"bud:1:{yyyymm}:tok")) > before_tok

    # Client disconnect mid-stream charges for text received so far and clears reservation
    before_disc_tok = int(await redis.get(f"bud:1:{yyyymm}:tok"))
    slow_stream_adapter = MockProviderAdapter(
        provider_name="gemini",
        stream_chunks=["First chunk before disconnect ", "second chunk"],
        chunk_delay_s=0.05,
    )
    app_disc = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": slow_stream_adapter},
        breaker=CircuitBreaker(redis, clock_ms=clock),
        rate_limiter=RateLimiter(redis, clock_ms=clock),
        budget_manager=bm,
        sleep_fn=_no_sleep,
    )
    async with app_disc.router.lifespan_context(app_disc):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_disc), base_url="http://test"
        ) as client:
            async with client.stream(
                "POST",
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32, "stream": True},
            ) as stream_resp:
                assert stream_resp.status_code == 200
                async for line in stream_resp.aiter_lines():
                    if "First chunk before disconnect" in line:
                        break  # Disconnect client mid-stream
            await _drain_bg(app_disc)
    assert await redis.hlen(f"bud:1:{yyyymm}:res") == 0
    assert int(await redis.get(f"bud:1:{yyyymm}:tok")) > before_disc_tok

    # Cancelled plain call releases reservation with 0 cost
    entered = asyncio.Event()

    class HangingPlain(ProviderAdapter):
        provider_name = "gemini"

        async def complete(self, request: dict[str, Any], model: ModelConfig) -> CompletionResult:
            entered.set()
            await asyncio.sleep(10.0)
            raise AssertionError("cancelled")

        async def stream(self, request: dict[str, Any], model: ModelConfig) -> AsyncIterator[StreamChunk]:
            raise NotImplementedError
            yield  # pragma: no cover

    before_inr = int(await redis.get(f"bud:1:{yyyymm}:inr"))
    app_cancel = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": HangingPlain()},
        breaker=CircuitBreaker(redis, clock_ms=clock),
        rate_limiter=RateLimiter(redis, clock_ms=clock),
        budget_manager=bm,
        sleep_fn=_no_sleep,
    )
    async with app_cancel.router.lifespan_context(app_cancel):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_cancel), base_url="http://test"
        ) as client:
            t = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {KEY_1}"},
                    json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
                )
            )
            await entered.wait()
            t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t
            await _drain_bg(app_cancel)
    assert await redis.hlen(f"bud:1:{yyyymm}:res") == 0
    assert int(await redis.get(f"bud:1:{yyyymm}:inr")) == before_inr
    await redis.aclose()


# --- 11 & 12. Fallback pays answering model's price; default max_tokens=1024 sent only when omitted ---


@pytest.mark.asyncio
async def test_11_and_12_fallback_pays_answering_model_and_default_output_cap() -> None:
    assert resolve_output_cap({"messages": []}) == (1024, True)
    assert resolve_output_cap({"messages": [], "max_tokens": 50}) == (50, False)
    assert resolve_output_cap({"messages": [], "max_tokens": 50, "max_completion_tokens": 200}) == (200, False)

    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    yyyymm = ist_month_info(clock())[0]
    db = FakeBudgetDB({KEY_1: _key_row(key_id=1, team_id=1)})
    gem_fail = MockProviderAdapter(
        provider_name="gemini",
        error_before_first_chunk=ProviderError("server_error", provider="gemini", status=500, message="fail"),
    )
    groq_ok = MockProviderAdapter(provider_name="groq", reply_text="groq-answer")

    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": gem_fail, "groq": groq_ok},
        breaker=CircuitBreaker(redis, clock_ms=clock),
        rate_limiter=RateLimiter(redis, clock_ms=clock),
        budget_manager=BudgetManager(redis, db_pool=db, clock_ms=clock),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # No max_tokens sent -> gateway injects max_tokens=1024 upstream
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r1.status_code == 200
            assert r1.headers["X-Tomato-Provider"] == "groq"
            assert groq_ok.calls[0]["request"]["max_tokens"] == 1024
            await _drain_bg(app)

            # Paid groq's openai/gpt-oss-20b list price for MockProvider's 10 in / 5 out
            groq_model = get_model_registry().get_model("openai/gpt-oss-20b")
            assert groq_model is not None
            expected_inr = calculate_cost_micro_inr(10, 5, groq_model, 90)
            assert int(await redis.get(f"bud:1:{yyyymm}:inr")) == expected_inr

            # Explicit max_tokens=77 -> NOT overwritten by 1024
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 77},
            )
            assert r2.status_code == 200
            assert groq_ok.calls[1]["request"]["max_tokens"] == 77
    await redis.aclose()


# --- 13. Month change at midnight IST, settling across that boundary ---


@pytest.mark.asyncio
async def test_13_ist_month_change_and_settle_across_midnight_boundary() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    # 2026-12-31 23:59:50 IST -> 10 seconds before 2027-01-01 00:00:00 IST
    before_midnight = int(datetime(2026, 12, 31, 23, 59, 50, tzinfo=IST).timestamp() * 1000)
    clock = FakeClock(before_midnight)
    bm = BudgetManager(redis, db_pool=FakeBudgetDB({}), clock_ms=clock)

    res_dec = await bm.reserve_team_budget(
        team_id=1, budget_micro_inr=10_000_000, token_budget=None, reserve_inr=1000, reserve_tok=50
    )
    assert res_dec.period_key == "202612"

    # Cross midnight IST into January 2027
    clock.advance_s(20)
    res_jan = await bm.reserve_team_budget(
        team_id=1, budget_micro_inr=10_000_000, token_budget=None, reserve_inr=1000, reserve_tok=50
    )
    assert res_jan.period_key == "202701"

    # Settling res_dec after midnight still settles into 202612, not 202701
    await bm.settle(res_dec, actual_inr=777, actual_tok=33)
    await bm.settle(res_jan, actual_inr=111, actual_tok=11)
    assert int(await redis.get("bud:1:202612:inr")) == 777
    assert int(await redis.get("bud:1:202701:inr")) == 111
    await redis.aclose()


# --- 14. Missing key rebuilt from fake traces total, including two concurrent callers ---


@pytest.mark.asyncio
async def test_14_missing_key_rebuilt_from_traces_with_concurrent_callers() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    yyyymm = ist_month_info(clock())[0]
    db = FakeBudgetDB(
        {KEY_1: _key_row(key_id=1, team_id=1, budget_micro_inr=5_000_000)},
        traces_total_inr=4_500_000,
        traces_total_tok=9000,
    )
    bm = BudgetManager(redis, db_pool=db, clock_ms=clock)

    # Two callers race when bud:1:{yyyymm}:inr is missing; SET NX ensures 4_500_000 is not doubled
    r1, r2 = await asyncio.gather(
        bm.reserve_team_budget(
            team_id=1, budget_micro_inr=5_000_000, token_budget=None, reserve_inr=100_000, reserve_tok=50
        ),
        bm.reserve_team_budget(
            team_id=1, budget_micro_inr=5_000_000, token_budget=None, reserve_inr=100_000, reserve_tok=50
        ),
    )
    await bm.settle(r1, actual_inr=50_000, actual_tok=10)
    await bm.settle(r2, actual_inr=50_000, actual_tok=10)

    assert int(await redis.get(f"bud:1:{yyyymm}:inr")) == 4_600_000
    assert int(await redis.get(f"bud:1:{yyyymm}:tok")) == 9020
    await redis.aclose()


# --- 15. Paid provider at its daily cap is skipped and another provider answers ---


@pytest.mark.asyncio
async def test_15_paid_provider_at_daily_cap_skipped_and_fallback_answers() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    db = FakeBudgetDB({KEY_1: _key_row(key_id=1, team_id=1)})
    anth_mock = MockProviderAdapter(provider_name="anthropic", reply_text="paid")
    gem_mock = MockProviderAdapter(provider_name="gemini", reply_text="free-fallback")

    # Daily cap = 0 INR -> anthropic (in PAID_PROVIDERS) is immediately at cap and skipped
    app = create_app(
        settings=Settings(free_tier_only=False, platform_daily_cap_inr=0),
        db_pool=db,
        redis_client=redis,
        providers={"anthropic": anth_mock, "gemini": gem_mock},
        breaker=CircuitBreaker(redis, clock_ms=clock),
        rate_limiter=RateLimiter(redis, clock_ms=clock),
        budget_manager=BudgetManager(redis, db_pool=db, clock_ms=clock, platform_daily_cap_inr=0),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 32},
            )
            assert resp.status_code == 200
            assert resp.headers["X-Tomato-Provider"] == "gemini"
            assert resp.headers["X-Tomato-Fallback"] == "true"
            assert len(anth_mock.calls) == 0
    await redis.aclose()


# --- 16. Redis down and Redis hanging: backup rpm & budget apply, paid skipped, delay ~250ms ---


@pytest.mark.asyncio
async def test_16_redis_hanging_uses_backup_rpm_budget_skips_paid_and_stays_near_250ms() -> None:
    class HangingRedis:
        def __init__(self) -> None:
            self.calls = 0

        async def get(self, _k: str):
            self.calls += 1
            await asyncio.sleep(5.0)

        async def set(self, *_a, **_kw):
            self.calls += 1
            await asyncio.sleep(5.0)

        async def mget(self, _keys):
            self.calls += 1
            await asyncio.sleep(5.0)

        def register_script(self, _src: str):
            async def _hang(*_a, **_kw):
                self.calls += 1
                await asyncio.sleep(5.0)

            return _hang

    hanging = HangingRedis()
    clock = FakeClock()
    db = FakeBudgetDB({KEY_1: _key_row(key_id=1, team_id=1, rpm=2, budget_micro_inr=20_000_000)})
    anth_mock = MockProviderAdapter(provider_name="anthropic", reply_text="paid-skip")
    gem_mock = MockProviderAdapter(provider_name="gemini", reply_text="backup-ok")

    app = create_app(
        settings=Settings(free_tier_only=False, platform_daily_cap_inr=60),
        db_pool=db,
        redis_client=hanging,
        providers={"anthropic": anth_mock, "gemini": gem_mock},
        breaker=CircuitBreaker(hanging, clock_ms=clock),
        rate_limiter=RateLimiter(hanging, clock_ms=clock),
        budget_manager=BudgetManager(hanging, db_pool=db, clock_ms=clock),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # Call 1: hits HangingRedis once (250 ms), skips anthropic (paid), succeeds via gemini
            t0 = time.perf_counter()
            r1 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "claude-haiku-5-5", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            )
            elapsed = time.perf_counter() - t0
            assert r1.status_code == 200
            assert r1.headers["X-Tomato-Provider"] == "gemini"
            assert len(anth_mock.calls) == 0
            assert hanging.calls == 1
            assert elapsed < 0.8

            # Call 2: succeeds (2/2 RPM in local backup)
            r2 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            )
            assert r2.status_code == 200

            # Call 3: rejected by in-memory backup RPM (rpm=2)
            r3 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY_1}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16},
            )
            assert r3.status_code == 429
            assert r3.json()["error"]["code"] == "rate_limit_exceeded"


# --- Found in review ---


@pytest.mark.asyncio
async def test_postgres_missing_or_hanging_uses_backup_and_never_saves_zero_spend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class HangingDB:
        @asynccontextmanager
        async def acquire(self):
            await asyncio.sleep(30)
            yield None

    monkeypatch.setattr(budget_module, "DB_REBUILD_TIMEOUT_S", 0.05)
    for db_pool in (None, HangingDB()):
        redis = fakeredis_aio.FakeRedis(decode_responses=True)
        bm = BudgetManager(redis, db_pool=db_pool)
        limits = {"team_id": 1, "budget_micro_inr": 100, "token_budget": None, "reserve_tok": 1}

        async with asyncio.timeout(2):
            reservation = await bm.reserve_team_budget(reserve_inr=60, **limits)
        assert reservation.used_redis is False
        assert await redis.keys("bud:*") == []  # a saved zero would erase real spend

        with pytest.raises(APIError) as exc_info:  # the backup budget still applies
            await bm.reserve_team_budget(reserve_inr=60, **limits)
        assert exc_info.value.code == "budget_exceeded"
        await redis.aclose()


@pytest.mark.asyncio
async def test_very_large_reservation_still_counts_as_open() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    bm = BudgetManager(redis, db_pool=FakeBudgetDB({}))
    limits = {"team_id": 1, "budget_micro_inr": 3 * 10**14, "token_budget": None, "reserve_tok": 1}
    await bm.reserve_team_budget(reserve_inr=2 * 10**14, **limits)
    with pytest.raises(APIError):
        await bm.reserve_team_budget(reserve_inr=2 * 10**14, **limits)
    await redis.aclose()


def test_reasoning_text_is_counted_when_a_stream_is_cut_short() -> None:
    parts: list[str] = []
    chunk = StreamChunk(data={"choices": [{"index": 0, "delta": {"reasoning": "thinking"}}]})
    _accumulate_stream_chunk(chunk, parts, {})
    assert parts == ["thinking"]


@pytest.mark.asyncio
async def test_invalid_unicode_is_a_400_and_a_real_disconnect_is_charged() -> None:
    """Talks ASGI directly, because httpx's test transport cannot disconnect mid-stream."""

    class StallingAdapter(MockProviderAdapter):
        async def stream(self, request: dict[str, Any], model: ModelConfig) -> AsyncIterator[StreamChunk]:
            yield StreamChunk(data={"choices": [{"index": 0, "delta": {"content": "x" * 40}}]})
            await asyncio.sleep(30)

    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    db = FakeBudgetDB({KEY_1: _key_row()})
    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": StallingAdapter(provider_name="gemini")},
    )

    async def call(body: bytes) -> int:
        first_text_sent = asyncio.Event()
        status = 0
        body_sent = False

        async def receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await first_text_sent.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict[str, Any]) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            elif message.get("body"):
                first_text_sent.set()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [
                (b"authorization", f"Bearer {KEY_1}".encode()),
                (b"content-type", b"application/json"),
            ],
            "client": ("test", 1),
            "server": ("test", 80),
        }
        async with asyncio.timeout(5):
            await app(scope, receive, send)
        return status

    request = {"messages": [{"role": "user", "content": "hi"}], "stream": True}
    async with app.router.lifespan_context(app):
        assert await call(json.dumps(request).encode()) == 200
        await _drain_bg(app)
        res_key = (await redis.keys("bud:*:res") or ["none"])[0]
        assert await redis.hlen(res_key) == 0
        tok_key = (await redis.keys("bud:*:tok"))[0]
        # 40 characters received = 10 tokens, plus the short prompt.
        assert 10 < int(await redis.get(tok_key)) < 20

        broken = {**request, "tools": [{"type": "function", "function": {"name": "\ud83d"}}]}
        assert await call(json.dumps(broken).encode()) == 400
    await redis.aclose()


@pytest.mark.asyncio
async def test_settlement_retries_and_still_charges_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(budget_module, "SETTLE_RETRY_DELAY_S", 0)
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    bm = BudgetManager(redis, db_pool=FakeBudgetDB({}), clock_ms=clock)
    reservation = await bm.reserve_team_budget(
        team_id=1, budget_micro_inr=100, token_budget=None, reserve_inr=60, reserve_tok=9
    )
    real_script = bm._settle_script
    calls = 0

    async def lose_first_reply(**kwargs: Any) -> Any:
        # The worst case: Redis did the work, but the gateway never heard back.
        nonlocal calls
        calls += 1
        result = await real_script(**kwargs)
        if calls == 1:
            raise ConnectionError
        return result

    bm._settle_script = lose_first_reply
    await bm.settle(reservation, actual_inr=25, actual_tok=3)

    assert calls == 2
    assert int(await redis.get(f"bud:1:{ist_month_info(clock())[0]}:inr")) == 25
    await redis.aclose()


def test_redis_client_waits_for_a_free_connection_instead_of_failing() -> None:
    client = create_redis_client(Settings())
    assert isinstance(client.connection_pool, BlockingConnectionPool)
