"""Regression tests for Milestone 2 review items 1-8."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import fakeredis.aioredis as fakeredis_aio
import httpx
import pytest

from gateway.app import create_app
from gateway.auth import KeyAuthenticator
from gateway.breaker import CircuitBreaker
from gateway.providers.base import (
    CompletionResult,
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    Usage,
    classify_http_status,
)
from gateway.providers.mock import MockProviderAdapter
from shared.config import Settings
from shared.models import ModelConfig
from shared.security import hash_api_key

TEST_KEY = "tom_m2_review_key_01"
TEST_KEY_HASH = hash_api_key(TEST_KEY)


class _Clock:
    def __init__(self, start_ms: int = 1_700_000_000_000) -> None:
        self.now_ms = start_ms

    def __call__(self) -> int:
        return self.now_ms

    def advance_s(self, seconds: float) -> None:
        self.now_ms += int(seconds * 1000)


class _SimpleRouteDB:
    def __init__(self, routes: list[dict[str, Any]] | None = None) -> None:
        self.queries = 0
        self._routes = (
            routes
            if routes is not None
            else [{"id": 1, "name": "default", "policy": "cheapest", "allowed_models": None}]
        )

    @asynccontextmanager
    async def acquire(self):
        db = self

        class _Conn:
            async def fetchrow(self, _q: str, key_hash: str) -> dict[str, Any] | None:
                db.queries += 1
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
                    "routes": db._routes,
                }

        yield _Conn()


async def _no_sleep(_s: float) -> None:
    return None


# --- Item 1: Plain call capped at 45 s while another candidate remains; no retry after timeout ---


@pytest.mark.asyncio
async def test_item1_plain_timeout_cap_and_no_retry_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("gateway.execution.PLAIN_ATTEMPT_CAP_S", 0.05)

    class HangingAdapter(ProviderAdapter):
        provider_name = "gemini"

        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, request: dict[str, Any], model: ModelConfig) -> CompletionResult:
            self.calls += 1
            await asyncio.sleep(5.0)
            raise AssertionError("should have timed out")

        async def stream(self, request: dict[str, Any], model: ModelConfig) -> AsyncIterator[StreamChunk]:
            raise NotImplementedError
            yield  # pragma: no cover

    hanging = HangingAdapter()
    groq_ok = MockProviderAdapter(provider_name="groq", reply_text="groq-won")
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    app = create_app(
        settings=Settings(),
        db_pool=_SimpleRouteDB(),
        redis_client=redis,
        providers={"gemini": hanging, "groq": groq_ok},
        breaker=CircuitBreaker(redis, clock_ms=_Clock()),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            t0 = time.perf_counter()
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
            )
            elapsed = time.perf_counter() - t0
            assert resp.status_code == 200
            assert resp.headers["X-Tomato-Provider"] == "groq"
            assert resp.headers["X-Tomato-Fallback"] == "true"
            assert hanging.calls == 1  # No retry after timeout
            assert elapsed < 1.0
    await redis.aclose()


# --- Item 2: Slow Redis capped at 250 ms across auth/breaker/TTFT, skipped for rest of request ---


@pytest.mark.asyncio
async def test_item2_slow_redis_capped_at_250ms_and_skipped_for_rest_of_request() -> None:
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

    hanging_redis = HangingRedis()
    gemini_ok = MockProviderAdapter(provider_name="gemini", reply_text="fast-ok")
    app = create_app(
        settings=Settings(),
        db_pool=_SimpleRouteDB(
            routes=[{"id": 1, "name": "default", "policy": "fastest", "allowed_models": None}]
        ),
        redis_client=hanging_redis,
        providers={"gemini": gemini_ok},
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            t0 = time.perf_counter()
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            elapsed = time.perf_counter() - t0
            assert resp.status_code == 200
            # Auth hit Redis once (250 ms timeout), then Redis was skipped for auth write,
            # TTFT lookup, breaker check, and breaker record!
            assert hanging_redis.calls == 1
            assert elapsed < 0.8


# --- Item 3: Fallback header false when policy skips unconfigured provider; true for named model ---


@pytest.mark.asyncio
async def test_item3_fallback_header_excludes_unconfigured_providers_for_policy_only() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    # openrouter is NOT configured (no key), gemini IS configured.
    # Under cheapest policy, openrouter/free is cheaper than gemini-3.5-flash-lite,
    # so policy must pick gemini-3.5-flash-lite as first choice (X-Tomato-Fallback: false).
    app = create_app(
        settings=Settings(),
        db_pool=_SimpleRouteDB(),
        redis_client=redis,
        providers={"gemini": MockProviderAdapter(provider_name="gemini", reply_text="ok")},
        breaker=CircuitBreaker(redis, clock_ms=_Clock()),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            r_policy = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_policy.status_code == 200
            assert r_policy.headers["X-Tomato-Provider"] == "gemini"
            assert r_policy.headers["X-Tomato-Fallback"] == "false"

            # Requested by name (openrouter/free has no key) -> falls back to gemini, Fallback=true
            r_named = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "openrouter/free", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_named.status_code == 200
            assert r_named.headers["X-Tomato-Provider"] == "gemini"
            assert r_named.headers["X-Tomato-Fallback"] == "true"
    await redis.aclose()


# --- Item 4: Provider-side 4xx (402, 404, 408 fall back & count; 400, 422 return to client) ---


@pytest.mark.asyncio
async def test_item4_provider_4xx_classification_and_fallback() -> None:
    assert classify_http_status(408) == "timeout"
    assert classify_http_status(402) == "provider_error"
    assert classify_http_status(404) == "provider_error"
    assert classify_http_status(400) == "bad_request"
    assert classify_http_status(422) == "bad_request"

    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    for status_code, kind in ((402, "provider_error"), (404, "provider_error"), (408, "timeout")):
        gem_err = MockProviderAdapter(
            provider_name="gemini",
            error_before_first_chunk=ProviderError(kind, provider="gemini", status=status_code, message="err"),
        )
        groq_ok = MockProviderAdapter(provider_name="groq", reply_text="groq-ok")
        app = create_app(
            settings=Settings(),
            db_pool=_SimpleRouteDB(),
            redis_client=redis,
            providers={"gemini": gem_err, "groq": groq_ok},
            breaker=CircuitBreaker(redis, clock_ms=_Clock()),
            sleep_fn=_no_sleep,
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {TEST_KEY}", "X-Tomato-Cache": "bypass"},
                    json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert resp.status_code == 200
                assert resp.headers["X-Tomato-Provider"] == "groq"
                assert len(gem_err.calls) == 1  # No retry on 402/404/408

    # 422 returns 400 to client without fallback
    gem_422 = MockProviderAdapter(
        provider_name="gemini",
        error_before_first_chunk=ProviderError("bad_request", provider="gemini", status=422, message="unprocessable"),
    )
    groq_unused = MockProviderAdapter(provider_name="groq", reply_text="unused")
    app_422 = create_app(
        settings=Settings(),
        db_pool=_SimpleRouteDB(),
        redis_client=redis,
        providers={"gemini": gem_422, "groq": groq_unused},
        breaker=CircuitBreaker(redis, clock_ms=_Clock()),
        sleep_fn=_no_sleep,
    )
    async with app_422.router.lifespan_context(app_422):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_422), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 400
            assert len(groq_unused.calls) == 0
    await redis.aclose()


# --- Item 5: TTFT recorded ONLY for streaming calls ---


@pytest.mark.asyncio
async def test_item5_ttft_recorded_only_for_streaming_calls() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    app = create_app(
        settings=Settings(),
        db_pool=_SimpleRouteDB(),
        redis_client=redis,
        providers={"gemini": MockProviderAdapter(provider_name="gemini", reply_text="ok", stream_chunks=["ok"])},
        breaker=CircuitBreaker(redis, clock_ms=_Clock()),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            r_plain = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_plain.status_code == 200
            await asyncio.sleep(0)
            assert await redis.get("ttft:gemini:gemini-3.5-flash-lite") is None

            r_stream = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}", "X-Tomato-Cache": "bypass"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert r_stream.status_code == 200
            await asyncio.sleep(0)
            assert await redis.get("ttft:gemini:gemini-3.5-flash-lite") is not None
    await redis.aclose()


# --- Item 6: Old/malformed cached auth entry reloads from Postgres ---


@pytest.mark.asyncio
async def test_item6_malformed_or_old_route_cache_reloads_from_postgres() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    db = _SimpleRouteDB(
        routes=[{"id": 1, "name": "default", "policy": "best", "allowed_models": ["gemini-3.5-flash-lite"]}]
    )
    auth = KeyAuthenticator()

    # Old M1 cached payload (missing 'routes')
    old_payload = {
        "key_id": 1,
        "team_id": 1,
        "team_name": "review-team",
        "rpm": 60,
        "budget_micro_inr": 20_000_000,
        "token_budget": None,
        "blocked_topics": [],
        "cache_enabled": True,
        "cache_threshold": 0.90,
        "cache_ttl_s": 3600,
        "default_route_id": 1,
    }
    await redis.set(f"cfg:key:{TEST_KEY_HASH}", json.dumps(old_payload))

    ctx = await auth.authenticate(f"Bearer {TEST_KEY}", redis_client=redis, db_pool=db)
    assert db.queries == 1
    assert len(ctx.routes) == 1
    assert ctx.routes[0].policy == "best"
    await redis.aclose()


# --- Item 7: Stale probe cannot close or re-open breaker; Lua survives SCRIPT FLUSH ---


@pytest.mark.asyncio
async def test_item7_stale_probe_cannot_close_or_reopen_and_survives_script_flush() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = _Clock()
    breaker = CircuitBreaker(redis, clock_ms=clock)

    # Open breaker for 20 s
    for _ in range(5):
        await breaker.record_failure("gemini", "gemini-3.5-flash-lite")
    clock.advance_s(21)

    # Flush Redis script cache (simulates Redis restart losing Lua cache)
    await redis.script_flush()

    probe1 = await breaker.check("gemini", "gemini-3.5-flash-lite")
    assert probe1.is_probe is True

    # Simulate probe1's lock expiring and probe2 acquiring the lock
    await redis.delete("cb:live:gemini:gemini-3.5-flash-lite:probe")
    probe2 = await breaker.check("gemini", "gemini-3.5-flash-lite")
    assert probe2.is_probe is True
    assert probe2.probe_token != probe1.probe_token

    # Stale probe1 finishes late with success -> MUST NOT close breaker or delete probe2's lock
    state, _ = await breaker.record_success("gemini", "gemini-3.5-flash-lite", decision=probe1)
    assert state == "open"
    assert await redis.get("cb:live:gemini:gemini-3.5-flash-lite:probe") == probe2.probe_token

    # Stale probe1 releasing probe -> MUST NOT delete probe2's lock
    await breaker.release_probe("gemini", "gemini-3.5-flash-lite", decision=probe1)
    assert await redis.get("cb:live:gemini:gemini-3.5-flash-lite:probe") == probe2.probe_token
    await redis.aclose()


# --- Item 8: All breakers open tries closest to recovery; cancelled probe releases lock ---


@pytest.mark.asyncio
async def test_item8_all_breakers_open_tries_closest_to_recovery() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = _Clock()
    breaker = CircuitBreaker(redis, clock_ms=clock)

    # Open gemini first (earliest recovery), then groq 5 s later. Groq is cheaper, so
    # choosing gemini shows that recovery time decides, not price.
    for _ in range(5):
        await breaker.record_failure("gemini", "gemini-3.5-flash-lite")
    clock.advance_s(5)
    for _ in range(5):
        await breaker.record_failure("groq", "openai/gpt-oss-20b")

    db = _SimpleRouteDB(
        routes=[
            {
                "id": 1,
                "name": "default",
                "policy": "cheapest",
                "allowed_models": ["gemini-3.5-flash-lite", "openai/gpt-oss-20b"],
            }
        ]
    )
    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={
            "gemini": MockProviderAdapter(provider_name="gemini", reply_text="gemini-closest"),
            "groq": MockProviderAdapter(provider_name="groq", reply_text="groq"),
        },
        breaker=breaker,
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 200
            assert resp.headers["X-Tomato-Provider"] == "gemini"
            assert resp.headers["X-Tomato-Fallback"] == "true"
    await redis.aclose()


@pytest.mark.asyncio
async def test_item8_cancelled_half_open_probe_through_full_request_path_releases_lock() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = _Clock()
    breaker = CircuitBreaker(redis, clock_ms=clock)

    for _ in range(5):
        await breaker.record_failure("gemini", "gemini-3.5-flash-lite")
    clock.advance_s(21)

    entered = asyncio.Event()

    class BlockingOnceAdapter(ProviderAdapter):
        provider_name = "gemini"

        def __init__(self) -> None:
            self.calls = 0

        async def complete(self, request: dict[str, Any], model: ModelConfig) -> CompletionResult:
            self.calls += 1
            if self.calls == 1:
                entered.set()
                await asyncio.sleep(10.0)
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
            raise NotImplementedError
            yield  # pragma: no cover

    adapter = BlockingOnceAdapter()
    app = create_app(
        settings=Settings(),
        db_pool=_SimpleRouteDB(),
        redis_client=redis,
        providers={"gemini": adapter},
        breaker=breaker,
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            task = asyncio.create_task(
                client.post(
                    "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {TEST_KEY}"},
                    json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
                )
            )
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # Probe lock must have been released so the next request immediately probes & closes breaker
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 200
            await asyncio.sleep(0)
            d = await breaker.check("gemini", "gemini-3.5-flash-lite")
            assert d.state == "closed"
    await redis.aclose()
