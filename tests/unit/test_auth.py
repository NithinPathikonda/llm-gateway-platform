"""Tests for API key authentication (gateway/auth.py)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import pytest

from gateway.auth import KeyAuthenticator, hash_api_key
from shared.schemas import APIError

RAW_KEY = "tom_live_super_secret_key_999"
RAW_KEY_HASH = hash_api_key(RAW_KEY)


def _sample_row(*, revoked: bool = False) -> dict[str, Any]:
    return {
        "key_id": 11,
        "team_id": 7,
        "rpm": 60,
        "revoked_at": datetime.now(timezone.utc) if revoked else None,
        "team_name": "eval-demo",
        "budget_micro_inr": 20_000_000,
        "token_budget": None,
        "blocked_topics": ["crypto"],
        "cache_enabled": True,
        "cache_threshold": 0.90,
        "cache_ttl_s": 3600,
        "default_route_id": 3,
    }


class FakeRedis:
    def __init__(self, *, fail_get: bool = False, fail_set: bool = False) -> None:
        self.store: dict[str, str] = {}
        self.fail_get = fail_get
        self.fail_set = fail_set
        self.get_calls = 0

    async def get(self, key: str) -> str | None:
        self.get_calls += 1
        if self.fail_get:
            raise ConnectionError("redis down")
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        if self.fail_set:
            raise ConnectionError("redis write down")
        self.store[key] = value
        return True


class FakeConn:
    def __init__(self, row: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        self._row = row
        self._error = error
        self.queries = 0

    async def fetchrow(self, query: str, key_hash: str) -> dict[str, Any] | None:
        self.queries += 1
        if self._error is not None:
            raise self._error
        return self._row


class FakePool:
    def __init__(self, row: dict[str, Any] | None = None, error: Exception | None = None) -> None:
        self.conn = FakeConn(row=row, error=error)

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


@pytest.mark.asyncio
async def test_missing_malformed_unknown_and_revoked_keys_return_401(
    caplog: pytest.LogCaptureFixture,
) -> None:
    auth = KeyAuthenticator()
    redis = FakeRedis()

    with caplog.at_level(logging.DEBUG):
        for header in (None, "", "Basic abc", "Bearer "):
            with pytest.raises(APIError) as exc_info:
                await auth.authenticate(header, redis_client=redis, db_pool=FakePool(row=None))
            assert exc_info.value.status_code == 401
            assert exc_info.value.code == "invalid_api_key"

        # Unknown key
        with pytest.raises(APIError) as exc_info:
            await auth.authenticate(
                f"Bearer {RAW_KEY}",
                redis_client=redis,
                db_pool=FakePool(row=None),
            )
        assert exc_info.value.status_code == 401
        assert exc_info.value.code == "invalid_api_key"
        assert RAW_KEY not in exc_info.value.message

        # Revoked key
        with pytest.raises(APIError) as exc_info:
            await auth.authenticate(
                f"Bearer {RAW_KEY}",
                redis_client=redis,
                db_pool=FakePool(row=_sample_row(revoked=True)),
            )
        assert exc_info.value.status_code == 401
        assert exc_info.value.code == "invalid_api_key"
        assert RAW_KEY not in exc_info.value.message

    assert RAW_KEY not in caplog.text


@pytest.mark.asyncio
async def test_lookup_order_local_then_redis_then_postgres_and_no_raw_key_cached() -> None:
    auth = KeyAuthenticator(in_process_ttl_s=5.0)
    redis = FakeRedis()
    pool = FakePool(row=_sample_row())

    # 1st call: miss local, miss Redis, hit Postgres -> populates Redis & local
    ctx1 = await auth.authenticate(f"Bearer {RAW_KEY}", redis_client=redis, db_pool=pool)
    assert ctx1.team_id == 7
    assert pool.conn.queries == 1
    assert redis.get_calls == 1

    # Verify Redis cache entry does NOT contain the raw key
    cache_key = f"cfg:key:{RAW_KEY_HASH}"
    assert cache_key in redis.store
    assert RAW_KEY not in redis.store[cache_key]

    # 2nd call: hits in-process 5s cache (no Redis or Postgres call)
    ctx2 = await auth.authenticate(f"Bearer {RAW_KEY}", redis_client=redis, db_pool=pool)
    assert ctx2 == ctx1
    assert redis.get_calls == 1
    assert pool.conn.queries == 1

    # Clear local cache -> 3rd call hits Redis (no Postgres call)
    auth.clear_local_cache()
    ctx3 = await auth.authenticate(f"Bearer {RAW_KEY}", redis_client=redis, db_pool=pool)
    assert ctx3 == ctx1
    assert redis.get_calls == 2
    assert pool.conn.queries == 1


@pytest.mark.asyncio
async def test_redis_down_falls_back_to_postgres(caplog: pytest.LogCaptureFixture) -> None:
    auth = KeyAuthenticator()
    redis = FakeRedis(fail_get=True, fail_set=True)
    pool = FakePool(row=_sample_row())

    with caplog.at_level(logging.DEBUG):
        ctx = await auth.authenticate(f"Bearer {RAW_KEY}", redis_client=redis, db_pool=pool)

    assert ctx.key_id == 11
    assert pool.conn.queries == 1
    assert RAW_KEY not in caplog.text


@pytest.mark.asyncio
async def test_postgres_unavailable_returns_503_never_401(
    caplog: pytest.LogCaptureFixture,
) -> None:
    auth = KeyAuthenticator()
    redis = FakeRedis()

    with caplog.at_level(logging.DEBUG):
        # Case 1: db_pool is None
        with pytest.raises(APIError) as exc_info:
            await auth.authenticate(f"Bearer {RAW_KEY}", redis_client=redis, db_pool=None)
        assert exc_info.value.status_code == 503
        assert RAW_KEY not in exc_info.value.message

        # Case 2: db_pool raises an error
        failing_pool = FakePool(error=RuntimeError("connection refused"))
        with pytest.raises(APIError) as exc_info2:
            await auth.authenticate(f"Bearer {RAW_KEY}", redis_client=redis, db_pool=failing_pool)
        assert exc_info2.value.status_code == 503
        assert RAW_KEY not in exc_info2.value.message

    assert RAW_KEY not in caplog.text
