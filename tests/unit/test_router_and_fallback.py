"""Unit tests for Milestone 2: routing, retries, fallback, chaos, and stream fixes."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import fakeredis.aioredis as fakeredis_aio
import httpx
import pytest

from gateway.app import create_app
from gateway.auth import AuthContext, RouteConfig
from gateway.breaker import CircuitBreaker
from gateway.providers.base import CompletionResult, ProviderAdapter, ProviderError, StreamChunk, Usage
from gateway.providers.mock import MockProviderAdapter
from gateway.providers.openai_compat import OpenAICompatAdapter
from gateway.router import build_candidate_order, parse_chaos_header, resolve_route
from shared.config import Settings
from shared.models import ModelConfig, get_model_registry
from shared.security import hash_api_key

TEAM_A_KEY = "tom_team_a_key"
TEAM_B_KEY = "tom_team_b_key"


class _FakeClock:
    def __init__(self, start_ms: int = 1_700_000_000_000) -> None:
        self.now_ms = start_ms

    def __call__(self) -> int:
        return self.now_ms


class _RouteDB:
    """In-memory DB returning team + routes in one row, matching gateway/auth.py."""

    def __init__(self, teams_by_key: dict[str, dict[str, Any]]) -> None:
        self._by_hash = {hash_api_key(k): v for k, v in teams_by_key.items()}

    @asynccontextmanager
    async def acquire(self):
        by_hash = self._by_hash

        class _Conn:
            async def fetchrow(self, _q: str, key_hash: str) -> dict[str, Any] | None:
                return by_hash.get(key_hash)

        yield _Conn()


def _team_row(
    *,
    team_id: int,
    name: str,
    routes: list[dict[str, Any]],
    default_route_id: int | None = 1,
) -> dict[str, Any]:
    return {
        "key_id": team_id,
        "team_id": team_id,
        "rpm": 60,
        "revoked_at": None,
        "team_name": name,
        "budget_micro_inr": 20_000_000,
        "token_budget": None,
        "blocked_topics": [],
        "cache_enabled": True,
        "cache_threshold": 0.90,
        "cache_ttl_s": 3600,
        "default_route_id": default_route_id,
        "routes": routes,
    }


@pytest.mark.asyncio
async def test_small_fixes_finish_reason_without_done_and_openrouter_timeout() -> None:
    registry = get_model_registry()
    assert registry.get_provider("openrouter").first_token_timeout_s == 30.0
    assert registry.get_provider("gemini").first_token_timeout_s == 10.0

    # finish_reason WITHOUT [DONE] is a complete stream
    complete_no_done = (
        'data: {"id":"1","object":"chat.completion.chunk",'
        '"choices":[{"index":0,"delta":{"content":"Done"},"finish_reason":"stop"}]}\n\n'
    ).encode("utf-8")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=complete_no_done))
    ) as client:
        adapter = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake",
            http_client=client,
        )
        chunks = [
            c
            async for c in adapter.stream(
                {"messages": [{"role": "user", "content": "hi"}]},
                registry.get_model("gemini-3.5-flash-lite"),
            )
        ]
        assert chunks[0].data["choices"][0]["delta"]["content"] == "Done"

    # [DONE] WITHOUT finish_reason is still an error
    done_no_finish = (
        'data: {"id":"1","object":"chat.completion.chunk",'
        '"choices":[{"index":0,"delta":{"content":"Half"},"finish_reason":null}]}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, content=done_no_finish))
    ) as client:
        adapter = OpenAICompatAdapter(
            provider_name="gemini",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            api_key="fake",
            http_client=client,
        )
        gen = adapter.stream(
            {"messages": [{"role": "user", "content": "hi"}]},
            registry.get_model("gemini-3.5-flash-lite"),
        )
        await anext(gen)
        with pytest.raises(ProviderError) as exc_info:
            await anext(gen)
        assert exc_info.value.kind == "stream_error"


def test_routing_policies_allowed_models_best_only_and_provider_diversity() -> None:
    registry = get_model_registry()
    routes = [
        RouteConfig(id=1, name="default", policy="cheapest", allowed_models=None),
        RouteConfig(
            id=2,
            name="fast_subset",
            policy="fastest",
            allowed_models=["gemini-3.5-flash-lite", "openai/gpt-oss-20b"],
        ),
        RouteConfig(id=3, name="quality", policy="best", allowed_models=None),
    ]
    ctx = AuthContext(
        key_id=1,
        team_id=1,
        team_name="t1",
        rpm=60,
        budget_micro_inr=20_000_000,
        token_budget=None,
        blocked_topics=[],
        cache_enabled=True,
        cache_threshold=0.90,
        cache_ttl_s=3600,
        default_route_id=1,
        routes=routes,
    )

    # Unknown route -> default route; best_only excluded from cheapest
    r_unk, req_m = resolve_route("route:nonexistent", ctx, registry)
    assert r_unk.name == "default" and req_m is None
    c_cheap = build_candidate_order(r_unk, req_m, registry)
    assert "claude-sonnet-5-6" not in [m.id for m in c_cheap]

    # Named route with allowed_models limits both primary and fallback
    r_fast, _ = resolve_route("route:fast_subset", ctx, registry)
    c_fast = build_candidate_order(
        r_fast,
        None,
        registry,
        ttft_ms_by_key={("gemini", "gemini-3.5-flash-lite"): 120.0, ("groq", "openai/gpt-oss-20b"): 300.0},
    )
    assert [m.id for m in c_fast] == ["gemini-3.5-flash-lite", "openai/gpt-oss-20b"]

    # Policy "best" includes best_only model first
    r_best, _ = resolve_route("route:quality", ctx, registry)
    c_best = build_candidate_order(r_best, None, registry)
    assert c_best[0].id == "claude-sonnet-5-6"
    # Provider diversity: second candidate is NOT anthropic
    assert c_best[1].provider != "anthropic"

    # Requesting best_only model by name puts it first even on cheapest default route
    r_def, explicit = resolve_route("claude-sonnet-5-6", ctx, registry)
    c_explicit = build_candidate_order(r_def, explicit, registry)
    assert c_explicit[0].id == "claude-sonnet-5-6"
    assert c_explicit[1].provider != "anthropic"

    # Chaos header ignores unknown providers
    valid = set(registry.providers.keys())
    assert parse_chaos_header("fail-provider=gemini", valid) == "gemini"
    assert parse_chaos_header("fail-provider=unknown_vendor", valid) is None


@pytest.mark.asyncio
async def test_chaos_on_each_provider_returns_200_plain_and_streaming_and_isolates_teams() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = _FakeClock()
    breaker = CircuitBreaker(redis, clock_ms=clock)
    db = _RouteDB(
        {
            TEAM_A_KEY: _team_row(
                team_id=1,
                name="team-a",
                routes=[{"id": 1, "name": "default", "policy": "cheapest", "allowed_models": None}],
            ),
            TEAM_B_KEY: _team_row(
                team_id=2,
                name="team-b",
                routes=[{"id": 2, "name": "default", "policy": "cheapest", "allowed_models": None}],
                default_route_id=2,
            ),
        }
    )
    providers = {
        "gemini": MockProviderAdapter(provider_name="gemini", reply_text="ok-gemini", stream_chunks=["ok-gemini"]),
        "groq": MockProviderAdapter(provider_name="groq", reply_text="ok-groq", stream_chunks=["ok-groq"]),
        "anthropic": MockProviderAdapter(provider_name="anthropic", reply_text="ok-anthropic", stream_chunks=["ok-anthropic"]),
        "openrouter": MockProviderAdapter(provider_name="openrouter", reply_text="ok-openrouter", stream_chunks=["ok-openrouter"]),
    }

    async def no_sleep(_s: float) -> None:
        return None

    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers=providers,
        breaker=breaker,
        sleep_fn=no_sleep,
        rng_fn=lambda: 0.0,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            for chaos_prov, target_model in (
                ("gemini", "gemini-3.5-flash-lite"),
                ("groq", "openai/gpt-oss-20b"),
                ("anthropic", "claude-haiku-5-5"),
                ("openrouter", "openrouter/free"),
            ):
                for is_stream in (False, True):
                    resp = await client.post(
                        "/v1/chat/completions",
                        headers={
                            "Authorization": f"Bearer {TEAM_A_KEY}",
                            "X-Tomato-Chaos": f"fail-provider={chaos_prov}",
                        },
                        json={
                            "model": target_model,
                            "messages": [{"role": "user", "content": "hi"}],
                            "stream": is_stream,
                        },
                    )
                    assert resp.status_code == 200
                    assert resp.headers["X-Tomato-Provider"] != chaos_prov
                    assert resp.headers["X-Tomato-Fallback"] == "true"

            # Team A's chaos (even 6 times) never affects Team B calling gemini directly
            for _ in range(6):
                await client.post(
                    "/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {TEAM_A_KEY}",
                        "X-Tomato-Chaos": "fail-provider=gemini",
                    },
                    json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
                )

            team_b_resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEAM_B_KEY}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert team_b_resp.status_code == 200
            assert team_b_resp.headers["X-Tomato-Provider"] == "gemini"
            assert team_b_resp.headers["X-Tomato-Fallback"] == "false"
    await redis.aclose()


@pytest.mark.asyncio
async def test_fallback_before_content_closes_stream_and_after_content_never_switches() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    db = _RouteDB(
        {
            TEAM_A_KEY: _team_row(
                team_id=1,
                name="team-a",
                routes=[{"id": 1, "name": "default", "policy": "cheapest", "allowed_models": None}],
            )
        }
    )

    # 1. Fail BEFORE content -> closes failed stream and falls back to groq
    fail_before = MockProviderAdapter(
        provider_name="gemini",
        error_before_first_chunk=ProviderError("server_error", provider="gemini", status=503, message="down"),
    )
    ok_groq = MockProviderAdapter(provider_name="groq", stream_chunks=["from-groq"])

    async def no_sleep(_s: float) -> None:
        return None

    app1 = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": fail_before, "groq": ok_groq},
        breaker=CircuitBreaker(redis, clock_ms=_FakeClock()),
        sleep_fn=no_sleep,
        rng_fn=lambda: 0.0,
    )
    async with app1.router.lifespan_context(app1):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEAM_A_KEY}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert resp.status_code == 200
            assert resp.headers["X-Tomato-Provider"] == "groq"
            assert resp.headers["X-Tomato-Fallback"] == "true"
            assert "from-groq" in resp.text
            assert "data: [DONE]" in resp.text
            # Retried once on 503 (2 attempts total on gemini) before falling back
            assert len(fail_before.calls) == 2

    # 2. Fail AFTER first content -> sends SSE error, NO [DONE], NEVER switches to groq
    fail_after = MockProviderAdapter(
        provider_name="gemini",
        stream_chunks=["partial", "rest"],
        error_after_first_chunk=ProviderError("stream_error", provider="gemini", message="cut off"),
    )
    untouched_groq = MockProviderAdapter(provider_name="groq", stream_chunks=["should-not-run"])
    app2 = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": fail_after, "groq": untouched_groq},
        breaker=CircuitBreaker(redis, clock_ms=_FakeClock()),
        sleep_fn=no_sleep,
    )
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEAM_A_KEY}", "X-Tomato-Cache": "bypass"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert resp.status_code == 200
            assert resp.headers["X-Tomato-Provider"] == "gemini"
            assert "partial" in resp.text
            assert '"error"' in resp.text
            assert "data: [DONE]" not in resp.text
            assert fail_after.stream_closed is True
            assert len(untouched_groq.calls) == 0
    await redis.aclose()


@pytest.mark.asyncio
async def test_400_no_fallback_unconfigured_key_falls_back_redis_down_and_all_failed_reasons() -> None:
    db = _RouteDB(
        {
            TEAM_A_KEY: _team_row(
                team_id=1,
                name="team-a",
                routes=[
                    {
                        "id": 1,
                        "name": "default",
                        "policy": "cheapest",
                        "allowed_models": ["gemini-3.5-flash-lite", "openai/gpt-oss-20b"],
                    }
                ],
            )
        }
    )

    class BrokenRedis:
        async def get(self, _k: str):
            raise ConnectionError("redis down")

        async def set(self, *_a, **_kw):
            raise ConnectionError("redis down")

        async def mget(self, _keys):
            raise ConnectionError("redis down")

        def register_script(self, _src: str):
            async def _boom(*_a, **_kw):
                raise ConnectionError("redis down")

            return _boom

    async def no_sleep(_s: float) -> None:
        return None

    # 1. Known model whose provider has no key falls back to groq (even with Redis down!)
    groq_ok = MockProviderAdapter(provider_name="groq", reply_text="groq-saved-it")
    app_fallback = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=BrokenRedis(),
        providers={"groq": groq_ok},
        sleep_fn=no_sleep,
    )
    async with app_fallback.router.lifespan_context(app_fallback):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_fallback), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEAM_A_KEY}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 200
            assert resp.headers["X-Tomato-Provider"] == "groq"
            assert resp.headers["X-Tomato-Fallback"] == "true"

    # 2. Request 400 returns 400 immediately without retry or fallback
    gemini_400 = MockProviderAdapter(
        provider_name="gemini",
        error_before_first_chunk=ProviderError("bad_request", provider="gemini", status=400, message="bad param"),
    )
    groq_unused = MockProviderAdapter(provider_name="groq", reply_text="unused")
    app_400 = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=BrokenRedis(),
        providers={"gemini": gemini_400, "groq": groq_unused},
        sleep_fn=no_sleep,
    )
    async with app_400.router.lifespan_context(app_400):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_400), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEAM_A_KEY}"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 400
            assert len(gemini_400.calls) == 1
            assert len(groq_unused.calls) == 0

    # 3. All providers failing returns 503 listing the reason for every candidate
    gemini_429 = MockProviderAdapter(
        provider_name="gemini",
        error_before_first_chunk=ProviderError("rate_limit", provider="gemini", status=429, retry_after=30.0, message="quota"),
    )
    groq_500 = MockProviderAdapter(
        provider_name="groq",
        error_before_first_chunk=ProviderError("server_error", provider="groq", status=500, message="boom"),
    )
    app_all_fail = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=BrokenRedis(),
        providers={"gemini": gemini_429, "groq": groq_500},
        sleep_fn=no_sleep,
        rng_fn=lambda: 0.0,
    )
    async with app_all_fail.router.lifespan_context(app_all_fail):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_all_fail), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEAM_A_KEY}"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert resp.status_code == 503
            msg = resp.json()["error"]["message"]
            assert resp.json()["error"]["code"] == "all_providers_failed"
            assert "gemini/gemini-3.5-flash-lite" in msg
            assert "groq/openai/gpt-oss-20b" in msg
            # 429 with Retry-After=30s moved on immediately (1 attempt, not 2)
            assert len(gemini_429.calls) == 1
            # 500 retried once (2 attempts)
            assert len(groq_500.calls) == 2
