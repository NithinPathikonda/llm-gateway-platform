"""Unit tests for GET /healthz."""

from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
import pytest

from gateway.app import create_app
from shared.config import Settings


class FakeConn:
    def __init__(self, result: object = 1, error: Exception | None = None) -> None:
        self._result = result
        self._error = error

    async def fetchval(self, query: str) -> object:
        if self._error is not None:
            raise self._error
        return self._result


class FakePool:
    def __init__(self, result: object = 1, error: Exception | None = None) -> None:
        self._conn = FakeConn(result=result, error=error)

    @asynccontextmanager
    async def acquire(self):
        yield self._conn


class FakeRedis:
    def __init__(self, pong: bool = True, error: Exception | None = None) -> None:
        self._pong = pong
        self._error = error

    async def ping(self) -> bool:
        if self._error is not None:
            raise self._error
        return self._pong


@pytest.mark.asyncio
async def test_healthz_ok_when_postgres_and_redis_healthy() -> None:
    app = create_app(
        settings=Settings(),
        db_pool=FakePool(result=1),
        redis_client=FakeRedis(pong=True),
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/healthz")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "postgres": "ok", "redis": "ok"}


@pytest.mark.asyncio
async def test_healthz_503_when_postgres_fails_without_leaking_secret() -> None:
    fake_secret = "super-secret-neon-password"
    app = create_app(
        settings=Settings(),
        db_pool=FakePool(error=RuntimeError(f"auth failed for {fake_secret}")),
        redis_client=FakeRedis(pong=True),
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/healthz")

    assert resp.status_code == 503
    assert fake_secret not in resp.text
    assert resp.json() == {
        "status": "degraded",
        "postgres": "error: RuntimeError",
        "redis": "ok",
    }


@pytest.mark.asyncio
async def test_healthz_503_when_redis_fails_without_leaking_secret() -> None:
    fake_secret = "super-secret-redis-password"
    app = create_app(
        settings=Settings(),
        db_pool=FakePool(result=1),
        redis_client=FakeRedis(error=ConnectionError(f"cannot connect using {fake_secret}")),
    )
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/healthz")

    assert resp.status_code == 503
    assert fake_secret not in resp.text
    assert resp.json() == {
        "status": "degraded",
        "postgres": "ok",
        "redis": "error: ConnectionError",
    }
