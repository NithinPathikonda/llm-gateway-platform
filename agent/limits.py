"""Public message length validation and Redis per-minute / per-day rate limiting.

Because ``/agent`` is publicly accessible without a login and sits behind the gateway
proxy (where every request arrives from the gateway's IP and ``X-Forwarded-For`` from
clients cannot be trusted), rate limits protect the platform's free-tier LLM quota using
atomic Redis minute and IST-day buckets with an in-memory fallback if Redis is down.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 1000
REDIS_LIMIT_TIMEOUT_S = 0.5
IST = timezone(timedelta(hours=5, minutes=30))

# Atomic minute + day check: increments both buckets, sets TTL on creation, and rolls
# back both counters on rejection so blocked per-minute bursts do not burn daily quota.
_RATE_LIMIT_LUA = """
local min_count = redis.call('INCR', KEYS[1])
if min_count == 1 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
end
local day_count = redis.call('INCR', KEYS[2])
if day_count == 1 then
    redis.call('EXPIRE', KEYS[2], tonumber(ARGV[4]))
end
if min_count > tonumber(ARGV[1]) then
    redis.call('DECR', KEYS[1])
    redis.call('DECR', KEYS[2])
    local ttl = redis.call('TTL', KEYS[1])
    if ttl < 1 then ttl = tonumber(ARGV[3]) end
    return {0, 'rpm', ttl}
end
if day_count > tonumber(ARGV[2]) then
    redis.call('DECR', KEYS[1])
    redis.call('DECR', KEYS[2])
    local ttl = redis.call('TTL', KEYS[2])
    if ttl < 1 then ttl = tonumber(ARGV[4]) end
    return {0, 'rpd', ttl}
end
return {1, 'ok', 0}
"""


class MessageValidationError(ValueError):
    """Raised when a public chat message is empty or exceeds 1,000 characters."""


@dataclass(frozen=True)
class LimitDecision:
    """Outcome of checking public per-minute and per-day rate limits."""

    allowed: bool
    reason: str  # "ok" | "rpm" | "rpd"
    retry_after_s: int
    message: str


def validate_customer_message(raw: Any) -> str:
    """Clean and validate a public chat message (non-empty, at most 1,000 characters).

    Strips NUL bytes and replaces invalid UTF-16 surrogates before measuring length.
    """
    if not isinstance(raw, str):
        raise MessageValidationError("Message must be text.")
    cleaned = raw.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    cleaned = cleaned.replace("\x00", "").strip()
    if not cleaned:
        raise MessageValidationError("Please enter a message.")
    if len(cleaned) > MAX_MESSAGE_CHARS:
        raise MessageValidationError(
            f"Message is too long ({len(cleaned)} characters). Maximum is {MAX_MESSAGE_CHARS} characters."
        )
    return cleaned


def _bucket_keys_and_ttls(scope: str, now_epoch: float) -> tuple[str, str, int, int]:
    """Compute the Redis keys and remaining TTLs for the current minute and IST day."""
    minute_slot = int(now_epoch // 60)
    seconds_left_in_minute = max(1, int(math.ceil((minute_slot + 1) * 60 - now_epoch)))

    now_ist = datetime.fromtimestamp(now_epoch, tz=IST)
    day_label = now_ist.strftime("%Y%m%d")
    next_midnight_ist = (now_ist + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    seconds_left_in_day = max(1, int(math.ceil((next_midnight_ist - now_ist).total_seconds())))

    min_key = f"agent:rl:{scope}:min:{minute_slot}"
    day_key = f"agent:rl:{scope}:day:{day_label}"
    return min_key, day_key, seconds_left_in_minute, seconds_left_in_day


class AgentRateLimiter:
    """Per-minute and per-day quota guard backed by Redis with in-memory fallback."""

    def __init__(
        self,
        redis_client: Any,
        *,
        rpm_limit: int = 20,
        rpd_limit: int = 200,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Configure per-minute and per-day caps for public ``/agent`` mutations."""
        self._redis = redis_client
        self.rpm_limit = max(1, int(rpm_limit))
        self.rpd_limit = max(1, int(rpd_limit))
        self._clock = clock
        self._mem_counts: dict[str, tuple[int, float]] = {}

    async def check(
        self,
        *,
        scope: str = "chat",
        rpm_override: int | None = None,
        rpd_override: int | None = None,
    ) -> LimitDecision:
        """Consume one unit in ``scope`` if within both minute and daily limits."""
        rpm = max(1, int(rpm_override if rpm_override is not None else self.rpm_limit))
        rpd = max(1, int(rpd_override if rpd_override is not None else self.rpd_limit))
        now = float(self._clock())
        min_key, day_key, min_ttl, day_ttl = _bucket_keys_and_ttls(scope, now)

        if self._redis is not None:
            try:
                async with asyncio.timeout(REDIS_LIMIT_TIMEOUT_S):
                    if hasattr(self._redis, "eval"):
                        res = await self._redis.eval(
                            _RATE_LIMIT_LUA,
                            2,
                            min_key,
                            day_key,
                            rpm,
                            rpd,
                            min_ttl + 5,
                            day_ttl + 60,
                        )
                        allowed_flag = int(res[0]) == 1
                        reason = str(res[1])
                        ttl_val = max(1, int(res[2]))
                        if allowed_flag:
                            return LimitDecision(True, "ok", 0, "")
                        return _denied_decision(
                            reason=reason,
                            retry_after_s=min_ttl if reason == "rpm" else min(ttl_val, day_ttl),
                            rpm=rpm,
                            rpd=rpd,
                        )
                    return await self._check_redis_commands(
                        min_key=min_key,
                        day_key=day_key,
                        min_ttl=min_ttl,
                        day_ttl=day_ttl,
                        rpm=rpm,
                        rpd=rpd,
                    )
            except Exception as exc:  # noqa: BLE001 - fall back to local memory on Redis outage
                logger.warning("Agent Redis rate-limit fallback (%s)", type(exc).__name__)

        return self._check_memory(
            min_key=min_key,
            day_key=day_key,
            min_ttl=min_ttl,
            day_ttl=day_ttl,
            now=now,
            rpm=rpm,
            rpd=rpd,
        )

    async def _check_redis_commands(
        self,
        *,
        min_key: str,
        day_key: str,
        min_ttl: int,
        day_ttl: int,
        rpm: int,
        rpd: int,
    ) -> LimitDecision:
        """Fallback command sequence for lightweight test doubles without Lua ``eval``."""
        min_count = int(await self._redis.incr(min_key))
        if min_count == 1 and hasattr(self._redis, "expire"):
            await self._redis.expire(min_key, min_ttl + 5)
        if min_count > rpm:
            if hasattr(self._redis, "decr"):
                await self._redis.decr(min_key)
            return _denied_decision(reason="rpm", retry_after_s=min_ttl, rpm=rpm, rpd=rpd)

        day_count = int(await self._redis.incr(day_key))
        if day_count == 1 and hasattr(self._redis, "expire"):
            await self._redis.expire(day_key, day_ttl + 60)
        if day_count > rpd:
            if hasattr(self._redis, "decr"):
                await self._redis.decr(min_key)
                await self._redis.decr(day_key)
            return _denied_decision(reason="rpd", retry_after_s=day_ttl, rpm=rpm, rpd=rpd)

        return LimitDecision(True, "ok", 0, "")

    def _check_memory(
        self,
        *,
        min_key: str,
        day_key: str,
        min_ttl: int,
        day_ttl: int,
        now: float,
        rpm: int,
        rpd: int,
    ) -> LimitDecision:
        """In-process backup limiter used when Redis is unreachable."""
        expired = [k for k, (_, exp) in self._mem_counts.items() if exp <= now]
        for key in expired:
            self._mem_counts.pop(key, None)

        min_val, min_exp = self._mem_counts.get(min_key, (0, now + min_ttl))
        day_val, day_exp = self._mem_counts.get(day_key, (0, now + day_ttl))

        if min_val + 1 > rpm:
            return _denied_decision(reason="rpm", retry_after_s=min_ttl, rpm=rpm, rpd=rpd)
        if day_val + 1 > rpd:
            return _denied_decision(reason="rpd", retry_after_s=day_ttl, rpm=rpm, rpd=rpd)

        self._mem_counts[min_key] = (min_val + 1, min_exp)
        self._mem_counts[day_key] = (day_val + 1, day_exp)
        return LimitDecision(True, "ok", 0, "")


def _denied_decision(*, reason: str, retry_after_s: int, rpm: int, rpd: int) -> LimitDecision:
    """Build a polite user-facing rate-limit message."""
    wait_s = max(1, int(retry_after_s))
    if reason == "rpd":
        msg = (
            f"Daily public demo limit reached ({rpd} requests per day). "
            "Please try again tomorrow after midnight IST."
        )
    else:
        msg = (
            f"Too many requests ({rpm} per minute limit). "
            f"Please wait {wait_s} seconds and try again."
        )
    return LimitDecision(False, reason, wait_s, msg)
