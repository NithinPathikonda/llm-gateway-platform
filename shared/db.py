"""Async Postgres (asyncpg) pool management and health check."""

from __future__ import annotations

import asyncio
from typing import Any

import asyncpg

from shared.config import Settings


async def create_db_pool(settings: Settings) -> asyncpg.Pool:
    """Create an asyncpg pool configured so Neon can scale to zero when idle.

    min_size=0 and max_inactive_connection_lifetime=60 ensure no idle sockets
    keep Neon awake during quiet periods.
    """
    kwargs: dict[str, Any] = {
        "dsn": settings.database_url.get_secret_value(),
        "min_size": 0,
        "max_size": 10,
        "max_inactive_connection_lifetime": 60.0,
        "timeout": 5.0,
    }
    cache_size = settings.effective_statement_cache_size()
    if cache_size is not None:
        kwargs["statement_cache_size"] = cache_size

    return await asyncpg.create_pool(**kwargs)


async def check_db_health(pool: asyncpg.Pool | None, timeout_s: float = 3.0) -> tuple[bool, str]:
    """Run SELECT 1 against Postgres and return (ok, safe_detail)."""
    if pool is None:
        return False, "pool not initialized"
    try:
        async with asyncio.timeout(timeout_s):
            async with pool.acquire() as conn:
                result = await conn.fetchval("SELECT 1")
        if result == 1:
            return True, "ok"
        return False, "unexpected query result"
    except TimeoutError:
        return False, "timeout"
    except Exception as exc:  # noqa: BLE001 - report error class only, never DSN/credentials
        return False, f"error: {type(exc).__name__}"
