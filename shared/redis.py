"""Redis client and health check."""

from __future__ import annotations

import asyncio

from redis.asyncio import Redis

from shared.config import Settings


def create_redis_client(settings: Settings) -> Redis:
    """Create a Redis client that returns text and gives up after 3 seconds.

    The short timeouts stop a slow Redis from holding up requests. No connection is
    made until the first command.
    """
    return Redis.from_url(
        settings.redis_url.get_secret_value(),
        decode_responses=True,
        socket_connect_timeout=3.0,
        socket_timeout=3.0,
    )


async def check_redis_health(client: Redis | None, timeout_s: float = 2.0) -> tuple[bool, str]:
    """Ping Redis and return (is healthy, short description).

    Never raises. Failures are described only by their error type, because the full
    message could contain the Redis URL and its password.
    """
    if client is None:
        return False, "client not initialized"
    try:
        async with asyncio.timeout(timeout_s):
            pong = await client.ping()
        if pong:
            return True, "ok"
        return False, "unexpected ping response"
    except TimeoutError:
        return False, "timeout"
    except Exception as exc:  # noqa: BLE001 - report error class only, never Redis URL/password
        return False, f"error: {type(exc).__name__}"
