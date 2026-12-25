"""Client disconnects and fallback in the shared provider-call loop."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

import fakeredis.aioredis as fakeredis_aio
import pytest

from gateway.auth import AuthContext
from gateway.budget import BudgetManager
from gateway.pipeline import handle_chat_completions
from gateway.providers.base import ProviderError, StreamChunk
from gateway.providers.mock import MockProviderAdapter
from shared.models import ModelConfig, get_model_registry
from shared.schemas import ChatCompletionRequest


class FakeRequest:
    """A client that leaves after ``leaves_after_s`` seconds, or never."""

    def __init__(self, leaves_after_s: float = float("inf")) -> None:
        self.headers: dict[str, str] = {}
        self._leaves_at = time.monotonic() + leaves_after_s

    async def is_disconnected(self) -> bool:
        return time.monotonic() >= self._leaves_at


class SilentAdapter(MockProviderAdapter):
    """Sends ``first`` (if any) and then nothing, like a provider that hangs."""

    first: str | None = None
    closed = False

    async def stream(self, request: dict[str, Any], model: ModelConfig) -> AsyncIterator[StreamChunk]:
        try:
            if self.first is not None:
                yield StreamChunk(data={"choices": [{"index": 0, "delta": {"content": self.first}}]})
            await asyncio.sleep(30)
        finally:
            self.closed = True


class ZeroSpendDB:
    """Stands in for Postgres when a month's spend is rebuilt."""

    def acquire(self) -> ZeroSpendDB:
        return self

    async def __aenter__(self) -> ZeroSpendDB:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def fetchrow(self, *_args: object) -> dict[str, int]:
        return {"total_inr": 0, "total_tok": 0}


async def _run(adapters: dict[str, Any], request: FakeRequest, **body: Any) -> tuple[Any, int, int]:
    """Send one streaming request. Return (response, tokens charged, open reservations)."""
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    tasks: set[asyncio.Task[Any]] = set()
    async with asyncio.timeout(5):
        response = await handle_chat_completions(
            raw_request=request,  # type: ignore[arg-type]
            body=ChatCompletionRequest(
                messages=[{"role": "user", "content": "hi"}], stream=True, **body
            ),
            auth_ctx=AuthContext(1, 1, "team", 60, 20_000_000, None, [], True, 0.90, 60, None),
            registry=get_model_registry(),
            adapters=adapters,
            redis_client=redis,
            budget_manager=BudgetManager(redis, db_pool=ZeroSpendDB()),
            background_tasks=tasks,
        )
        await asyncio.gather(*tasks)
    charged = int(await redis.get((await redis.keys("bud:*:tok"))[0]))
    still_open = await redis.hlen((await redis.keys("bud:*:res") or ["none"])[0])
    await redis.aclose()
    return response, charged, still_open


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "extra", "is_charged"),
    [
        ('{"a": "' + "x" * 40, {"response_format": {"type": "json_object"}}, True),
        (None, {"response_format": {"type": "json_object"}}, False),
        (None, {}, False),
    ],
    ids=["json-partly-received", "json-nothing-received", "normal-nothing-received"],
)
async def test_leaving_while_the_provider_is_silent_frees_the_budget(
    first: str | None, extra: dict[str, Any], is_charged: bool
) -> None:
    adapter = SilentAdapter(provider_name="groq")
    adapter.first = first
    started = time.monotonic()

    response, charged, still_open = await _run({"groq": adapter}, FakeRequest(0.1), **extra)

    assert time.monotonic() - started < 2
    assert response.status_code == 499
    assert adapter.closed
    assert still_open == 0
    assert (charged > 0) is is_charged


@pytest.mark.asyncio
async def test_json_stream_that_fails_halfway_falls_back() -> None:
    broken = MockProviderAdapter(
        provider_name="groq",
        stream_chunks=['{"a":', "1}"],
        error_after_first_chunk=ProviderError("stream_error", provider="groq", message="cut"),
    )
    working = MockProviderAdapter(provider_name="gemini", stream_chunks=['{"b":', "2}"])

    response, _, still_open = await _run(
        {"groq": broken, "gemini": working},
        FakeRequest(),
        response_format={"type": "json_object"},
    )

    events = "".join([event async for event in response.body_iterator])
    assert response.headers["X-Tomato-Provider"] == "gemini"
    assert response.headers["X-Tomato-Fallback"] == "true"
    assert '\\"b\\"' in events and '\\"a\\"' not in events
    assert events.endswith("data: [DONE]\n\n")
    assert still_open == 0
