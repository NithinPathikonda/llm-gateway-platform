"""Postgres connection pool creation and health check.

Used at startup and on ``/healthz`` by both ``gateway/app.py`` and ``control/app.py``.
Uses ``asyncpg`` directly (no ORM) and disables prepared-statement caching automatically
for pooled Neon URLs so connection switching cannot break prepared statements.
"""

from __future__ import annotations

import asyncio
from typing import Any

import asyncpg

from shared.config import Settings


async def create_db_pool(settings: Settings) -> asyncpg.Pool:
    """Create a pool of at most 10 Postgres connections.

    It keeps no minimum number open and closes connections after 60 idle seconds. That
    lets Neon, our hosted Postgres, go to sleep when there is no traffic.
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
    """Run ``SELECT 1`` and return (is healthy, short description).

    Never raises. Failures are described only by their error type, because the full
    message could contain the database URL and its password.
    """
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
