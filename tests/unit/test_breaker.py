"""Unit tests for gateway/breaker.py running real Lua scripts in fakeredis[lua]."""

from __future__ import annotations

import asyncio

import fakeredis.aioredis as fakeredis_aio
import pytest

from gateway.breaker import CircuitBreaker, should_count_error
from gateway.providers.base import ProviderError


class FakeClock:
    def __init__(self, start_ms: int = 1_700_000_000_000) -> None:
        self.now_ms = start_ms

    def __call__(self) -> int:
        return self.now_ms

    def advance_s(self, seconds: float) -> None:
        self.now_ms += int(seconds * 1000)


def test_should_count_error_rules() -> None:
    for kind in ("rate_limit", "server_error", "timeout", "connection", "auth", "stream_error"):
        assert should_count_error(ProviderError(kind, provider="gemini")) is True
    assert should_count_error(ProviderError("bad_request", provider="gemini", status=400)) is False


@pytest.mark.asyncio
async def test_breaker_opens_half_opens_with_one_probe_closes_and_reopens_doubled() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    breaker = CircuitBreaker(redis, clock_ms=clock)

    # 6 successes + 4 failures -> still closed (< 5 failures and < 50%)
    for _ in range(6):
        await breaker.record_success("gemini", "gemini-2.5-flash-lite")
    for _ in range(4):
        state, _ = await breaker.record_failure("gemini", "gemini-2.5-flash-lite")
        assert state == "closed"

    # 5th failure out of 11 total (45%) -> still closed
    state, _ = await breaker.record_failure("gemini", "gemini-2.5-flash-lite")
    assert state == "closed"

    # 6th failure out of 12 total (50% and >= 5) -> opens for 20 s
    state, open_until = await breaker.record_failure("gemini", "gemini-2.5-flash-lite")
    assert state == "open"
    assert open_until == clock.now_ms + 20_000

    # While open (before 20 s), check() blocks
    clock.advance_s(10)
    d_open = await breaker.check("gemini", "gemini-2.5-flash-lite")
    assert d_open.allowed is False
    assert d_open.state == "open"
    assert d_open.open_until_ms == open_until

    # Advance past 20 s -> half-open: 5 concurrent checks yield EXACTLY ONE probe
    clock.advance_s(11)
    decisions = await asyncio.gather(
        *(breaker.check("gemini", "gemini-2.5-flash-lite") for _ in range(5))
    )
    probes = [d for d in decisions if d.allowed]
    busy = [d for d in decisions if not d.allowed]
    assert len(probes) == 1
    assert probes[0].state == "half_open"
    assert probes[0].is_probe is True
    assert len(busy) == 4
    assert all(d.state == "half_open_busy" for d in busy)

    # Probe fails -> re-opens with doubled wait (40 s)
    state, open_until_2 = await breaker.record_failure(
        "gemini", "gemini-2.5-flash-lite", decision=probes[0]
    )
    assert state == "open"
    assert open_until_2 == clock.now_ms + 40_000

    # Advance 40 s -> probe fails again -> doubles to 80 s
    clock.advance_s(40)
    probe2 = await breaker.check("gemini", "gemini-2.5-flash-lite")
    assert probe2.is_probe is True
    state, open_until_3 = await breaker.record_failure(
        "gemini", "gemini-2.5-flash-lite", decision=probe2
    )
    assert state == "open"
    assert open_until_3 == clock.now_ms + 80_000

    # Advance 80 s -> probe fails again -> capped at 120 s (not 160 s)
    clock.advance_s(80)
    probe3 = await breaker.check("gemini", "gemini-2.5-flash-lite")
    assert probe3.is_probe is True
    state, open_until_4 = await breaker.record_failure(
        "gemini", "gemini-2.5-flash-lite", decision=probe3
    )
    assert state == "open"
    assert open_until_4 == clock.now_ms + 120_000

    # Advance 120 s -> probe succeeds -> closes cleanly
    clock.advance_s(120)
    probe4 = await breaker.check("gemini", "gemini-2.5-flash-lite")
    assert probe4.is_probe is True
    state, until = await breaker.record_success(
        "gemini", "gemini-2.5-flash-lite", decision=probe4
    )
    assert state == "closed"
    assert until == 0

    after = await breaker.check("gemini", "gemini-2.5-flash-lite")
    assert after.allowed is True
    assert after.state == "closed"
    await redis.aclose()


@pytest.mark.asyncio
async def test_breaker_release_probe_on_cancellation_and_chaos_isolation() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    breaker = CircuitBreaker(redis, clock_ms=clock)

    # Open live breaker with 5 failures
    for _ in range(5):
        await breaker.record_failure("groq", "openai/gpt-oss-20b")
    clock.advance_s(21)

    # Acquire half-open probe, then release it (simulating cancelled request)
    probe = await breaker.check("groq", "openai/gpt-oss-20b")
    assert probe.is_probe is True
    blocked = await breaker.check("groq", "openai/gpt-oss-20b")
    assert blocked.allowed is False

    await breaker.release_probe("groq", "openai/gpt-oss-20b", decision=probe)

    # Next caller immediately acquires the probe without waiting 15 s
    probe2 = await breaker.check("groq", "openai/gpt-oss-20b")
    assert probe2.is_probe is True

    # Chaos isolation: Team 1 chaos failures never affect Team 2 or live breaker
    for _ in range(6):
        await breaker.record_failure(
            "anthropic", "claude-haiku-5-5", team_id=1, is_chaos=True
        )
    assert (await breaker.check("anthropic", "claude-haiku-5-5", team_id=1, is_chaos=True)).allowed is False
    assert (await breaker.check("anthropic", "claude-haiku-5-5", team_id=2, is_chaos=True)).allowed is True
    assert (await breaker.check("anthropic", "claude-haiku-5-5", is_chaos=False)).allowed is True
    await redis.aclose()


@pytest.mark.asyncio
async def test_breaker_fails_open_when_redis_is_down() -> None:
    class BrokenRedis:
        def register_script(self, _src: str):
            async def _boom(*_args, **_kwargs):
                raise ConnectionError("redis unreachable")

            return _boom

    breaker = CircuitBreaker(BrokenRedis())
    decision = await breaker.check("gemini", "gemini-2.5-flash-lite")
    assert decision.allowed is True
    assert decision.state == "bypassed"
    assert await breaker.record_failure("gemini", "gemini-2.5-flash-lite") == ("bypassed", 0)
    assert await breaker.record_success("gemini", "gemini-2.5-flash-lite") == ("bypassed", 0)


@pytest.mark.asyncio
async def test_probe_slower_than_its_lock_can_still_close_the_breaker() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    clock = FakeClock()
    breaker = CircuitBreaker(redis, clock_ms=clock)
    target = ("gemini", "gemini-2.5-flash-lite")
    lock = "cb:live:gemini:gemini-2.5-flash-lite:probe"

    async def open_then_probe():
        await redis.flushall()
        for _ in range(5):
            await breaker.record_failure(*target)
        clock.advance_s(21)
        return await breaker.check(*target)

    # The lock expired while the provider was answering, and nobody else took over.
    slow = await open_then_probe()
    await redis.delete(lock)
    assert (await breaker.record_success(*target, decision=slow))[0] == "closed"

    # Another probe failed and re-opened the breaker, so the late success is out of date.
    late = await open_then_probe()
    await redis.delete(lock)
    newer = await breaker.check(*target)
    await breaker.record_failure(*target, decision=newer)
    assert (await breaker.record_success(*target, decision=late))[0] == "open"
    await redis.aclose()
