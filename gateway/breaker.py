"""Redis-backed atomic circuit breaker (per provider + model).

State transitions run in Lua using the Redis server clock (TIME):
- Closed -> open: at least 5 failures and at least 50% failures in 30 s.
- Open: skipped for 20 s (or provider Retry-After); doubles on re-open up to 120 s.
- Half-open: one probe guarded by SET NX EX 15; success closes, failure re-opens.
- Chaos failures use isolated ``cb:chaos:{team_id}:...`` keys so tests cannot open
  the live breaker for other teams.
- If Redis is down, breaker checks fail open so requests are still served.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gateway.providers.base import ProviderError

logger = logging.getLogger(__name__)

LUA_DIR = Path(__file__).resolve().parents[1] / "shared" / "lua"
CHECK_SCRIPT_SRC = (LUA_DIR / "breaker_check.lua").read_text(encoding="utf-8")
RECORD_SCRIPT_SRC = (LUA_DIR / "breaker_record.lua").read_text(encoding="utf-8")
RELEASE_SCRIPT_SRC = (LUA_DIR / "breaker_release_probe.lua").read_text(encoding="utf-8")

PROBE_TTL_S = 15
REDIS_OP_TIMEOUT_S = 0.25

# Error kinds that count as provider failures for the circuit breaker.
# Request 400s (bad_request) and client disconnects are intentionally excluded.
COUNTED_ERROR_KINDS: frozenset[str] = frozenset(
    {
        "rate_limit",
        "server_error",
        "timeout",
        "connection",
        "auth",
        "provider_error",
        "stream_error",
    }
)


def should_count_error(exc: ProviderError) -> bool:
    """Return True if this provider error should count toward opening the breaker."""
    return exc.kind in COUNTED_ERROR_KINDS


@dataclass(frozen=True)
class BreakerDecision:
    """Result of checking a circuit breaker before attempting a call."""

    allowed: bool
    state: str  # "closed", "open", "half_open", "half_open_busy", or "bypassed"
    open_until_ms: int = 0
    probe_token: str | None = None
    redis_failed: bool = False

    @property
    def is_probe(self) -> bool:
        """Return True if this decision granted the single half-open recovery probe."""
        return self.state == "half_open" and self.probe_token is not None


class CircuitBreaker:
    """Executes atomic Redis Lua scripts for per-(provider, model) circuit breakers."""

    def __init__(
        self,
        redis_client: Any,
        *,
        clock_ms: Callable[[], int] | None = None,
    ) -> None:
        """Create a breaker bound to ``redis_client``.

        Args:
            redis_client: An asyncio Redis client, or None (fail-open).
            clock_ms: Optional callable returning epoch milliseconds, used ONLY in
                unit tests for deterministic time control. Production passes None so
                Lua uses Redis's own ``TIME`` command.
        """
        self._redis = redis_client
        self._clock_ms = clock_ms
        has_lua = redis_client is not None and hasattr(redis_client, "register_script")
        self._check_script = (
            redis_client.register_script(CHECK_SCRIPT_SRC) if has_lua else None
        )
        self._record_script = (
            redis_client.register_script(RECORD_SCRIPT_SRC) if has_lua else None
        )
        self._release_script = (
            redis_client.register_script(RELEASE_SCRIPT_SRC) if has_lua else None
        )

    @staticmethod
    def _prefix(*, team_id: int | None, is_chaos: bool) -> str:
        """Return the Redis key prefix, isolating chaos failures per team."""
        if is_chaos and team_id is not None:
            return f"cb:chaos:{team_id}"
        return "cb:live"

    @classmethod
    def _keys(
        cls,
        provider: str,
        model: str,
        *,
        team_id: int | None = None,
        is_chaos: bool = False,
    ) -> tuple[str, str, str]:
        """Return the ``(state_key, events_key, probe_key)`` tuple for a candidate."""
        base = f"{cls._prefix(team_id=team_id, is_chaos=is_chaos)}:{provider}:{model}"
        return f"{base}:state", f"{base}:events", f"{base}:probe"

    def _now_arg(self) -> str:
        """Return the test clock override in epoch ms, or empty string to use Redis TIME."""
        return str(int(self._clock_ms())) if self._clock_ms is not None else ""

    async def check(
        self,
        provider: str,
        model: str,
        *,
        team_id: int | None = None,
        is_chaos: bool = False,
    ) -> BreakerDecision:
        """Check whether a call to (provider, model) is allowed right now."""
        if self._check_script is None:
            return BreakerDecision(allowed=True, state="bypassed")

        state_key, _events_key, probe_key = self._keys(
            provider, model, team_id=team_id, is_chaos=is_chaos
        )
        token = uuid.uuid4().hex
        try:
            async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                res = await self._check_script(
                    keys=[state_key, probe_key],
                    args=[self._now_arg(), token, str(PROBE_TTL_S)],
                )
            allowed = int(res[0]) == 1
            state = res[1].decode() if isinstance(res[1], bytes) else str(res[1])
            open_until_ms = int(res[2])
            return BreakerDecision(
                allowed=allowed,
                state=state,
                open_until_ms=open_until_ms,
                probe_token=token if state == "half_open" else None,
            )
        except Exception as exc:  # noqa: BLE001 - fail open when Redis is down or slow
            logger.warning("Breaker check skipped (Redis %s)", type(exc).__name__)
            return BreakerDecision(allowed=True, state="bypassed", redis_failed=True)

    async def record_success(
        self,
        provider: str,
        model: str,
        *,
        decision: BreakerDecision | None = None,
        team_id: int | None = None,
        is_chaos: bool = False,
    ) -> tuple[str, int]:
        """Record a successful provider call."""
        if self._record_script is None:
            return "bypassed", 0

        state_key, events_key, probe_key = self._keys(
            provider, model, team_id=team_id, is_chaos=is_chaos
        )
        was_probe = "1" if (decision and decision.is_probe) else "0"
        token = (decision.probe_token or "") if decision else ""
        try:
            async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                res = await self._record_script(
                    keys=[state_key, events_key, probe_key],
                    args=[self._now_arg(), "1", was_probe, token, "0", uuid.uuid4().hex[:12]],
                )
            state = res[0].decode() if isinstance(res[0], bytes) else str(res[0])
            return state, int(res[1])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Breaker record_success skipped (Redis %s)", type(exc).__name__)
            return "bypassed", 0

    async def record_failure(
        self,
        provider: str,
        model: str,
        *,
        decision: BreakerDecision | None = None,
        retry_after_s: float | None = None,
        team_id: int | None = None,
        is_chaos: bool = False,
    ) -> tuple[str, int]:
        """Record a counted provider failure (may open or re-open the breaker)."""
        if self._record_script is None:
            return "bypassed", 0

        state_key, events_key, probe_key = self._keys(
            provider, model, team_id=team_id, is_chaos=is_chaos
        )
        was_probe = "1" if (decision and decision.is_probe) else "0"
        token = (decision.probe_token or "") if decision else ""
        retry_ms = str(int(max(0.0, retry_after_s) * 1000)) if retry_after_s is not None else "0"
        try:
            async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                res = await self._record_script(
                    keys=[state_key, events_key, probe_key],
                    args=[self._now_arg(), "0", was_probe, token, retry_ms, uuid.uuid4().hex[:12]],
                )
            state = res[0].decode() if isinstance(res[0], bytes) else str(res[0])
            return state, int(res[1])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Breaker record_failure skipped (Redis %s)", type(exc).__name__)
            return "bypassed", 0

    async def release_probe(
        self,
        provider: str,
        model: str,
        *,
        decision: BreakerDecision | None,
        team_id: int | None = None,
        is_chaos: bool = False,
    ) -> None:
        """Release the half-open probe lock if a probe request was cancelled or hit a 400."""
        if self._release_script is None or not decision or not decision.is_probe:
            return

        _state_key, _events_key, probe_key = self._keys(
            provider, model, team_id=team_id, is_chaos=is_chaos
        )
        try:
            async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                await self._release_script(keys=[probe_key], args=[decision.probe_token or ""])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Breaker release_probe skipped (Redis %s)", type(exc).__name__)
