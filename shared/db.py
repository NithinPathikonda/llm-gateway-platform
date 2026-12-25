"""Postgres connection pool creation, safe bounded checkout, and health check.

Used at startup, on ``/healthz``, and by every database query in ``gateway/`` and
``control/``. Uses ``asyncpg`` directly (no ORM) and disables prepared-statement caching
automatically for pooled Neon URLs so connection switching cannot break prepared statements.

``db_connection`` bounds connection acquisition, query execution, and pool release under
one deadline. If a query times out, is cancelled, or hits a broken transport, the
connection is terminated before release so ``pool.release()`` never hangs waiting for a
frozen Postgres server to acknowledge cancellation or ``RESET``.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator
from typing import Any

import asyncpg

from shared.config import Settings

# Exceptions that indicate the TCP/Postgres session itself cannot be trusted for reuse.
# Ordinary SQL errors (such as UniqueViolationError) are NOT included so healthy
# connections return to the pool normally.
_BROKEN_CONNECTION_ERRORS = (
    TimeoutError,
    asyncio.CancelledError,
    OSError,
    asyncpg.PostgresConnectionError,
    asyncpg.FatalPostgresError,
    asyncpg.InterfaceError,
)

# Short grace period given to pool.release() after a connection was already terminated,
# so even a custom/broken pool whose release() hangs cannot block a request forever.
_TERMINATED_RELEASE_GRACE_S = 0.1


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


@contextlib.asynccontextmanager
async def db_connection(pool: Any, timeout_s: float) -> AsyncIterator[Any]:
    """Acquire a connection from ``pool`` and enforce ``timeout_s`` across the whole checkout.

    On timeout, task cancellation, or a broken connection error, ``conn.terminate()`` is
    called before ``pool.release(conn)`` so ``asyncpg`` returns the slot synchronously
    instead of waiting indefinitely on a frozen server. Ordinary SQL errors leave the
    healthy connection intact.

    Also supports lightweight in-memory test pools that implement ``pool.acquire()`` only
    as an async context manager without ``pool.release()``.
    """
    budget_s = max(0.001, float(timeout_s))
    loop = asyncio.get_running_loop()
    deadline = loop.time() + budget_s

    if not hasattr(pool, "release"):
        async with asyncio.timeout_at(deadline):
            async with pool.acquire() as conn:
                yield conn
        return

    try:
        acq = pool.acquire(timeout=budget_s)
    except TypeError:
        acq = pool.acquire()

    async with asyncio.timeout_at(deadline):
        conn = await acq

    terminated = False
    try:
        async with asyncio.timeout_at(deadline):
            yield conn
    except _BROKEN_CONNECTION_ERRORS:
        terminated = True
        if hasattr(conn, "terminate"):
            conn.terminate()
        raise
    finally:
        release_budget = (
            _TERMINATED_RELEASE_GRACE_S
            if terminated
            else max(_TERMINATED_RELEASE_GRACE_S, deadline - loop.time())
        )
        try:
            async with asyncio.timeout(release_budget):
                try:
                    await pool.release(conn, timeout=release_budget)
                except TypeError:
                    await pool.release(conn)
        except TimeoutError:
            # If release() itself hung on a newly frozen server, force-close the socket
            # and never block the caller from completing.
            if not terminated and hasattr(conn, "terminate"):
                conn.terminate()


async def check_db_health(pool: asyncpg.Pool | None, timeout_s: float = 3.0) -> tuple[bool, str]:
    """Run ``SELECT 1`` within ``timeout_s`` and return ``(is_healthy, short_detail)``.

    Never raises. Failures are described only by their error type, because the full
    message could contain the database URL and its password.
    """
    if pool is None:
        return False, "pool not initialized"
    try:
        async with db_connection(pool, timeout_s) as conn:
            result = await conn.fetchval("SELECT 1")
        if result == 1:
            return True, "ok"
        return False, "unexpected query result"
    except TimeoutError:
        return False, "timeout"
    except Exception as exc:  # noqa: BLE001 - report error class only, never DSN/credentials
        return False, f"error: {type(exc).__name__}"
