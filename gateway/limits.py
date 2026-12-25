"""Per-API-key sliding-window rate limiter with Redis Lua and a bounded in-memory backup.

Called by ``gateway/pipeline.py`` as the first check after API-key authentication.
Enforces requests per minute (RPM) over a 60-second window and raises HTTP 429
``rate_limit_exceeded`` with a ``Retry-After`` header when the limit is reached.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from shared.schemas import APIError

logger = logging.getLogger(__name__)

LUA_DIR = Path(__file__).resolve().parents[1] / "shared" / "lua"
RATE_LIMIT_SCRIPT_SRC = (LUA_DIR / "rate_limit.lua").read_text(encoding="utf-8")

WINDOW_MS = 60_000
REDIS_OP_TIMEOUT_S = 0.25
MAX_BACKUP_KEYS = 4096


class RateLimiter:
    """Enforces per-key requests-per-minute (RPM) limits over a 60 s sliding window.

    Primary state lives in Redis (``rl:{key_id}``) via an atomic Lua script using the
    Redis server clock. If Redis is down or exceeds 250 ms, this process falls back
    to a bounded in-memory sliding window per key so requests keep working safely.
    """

    def __init__(
        self,
        redis_client: Any,
        *,
        clock_ms: Callable[[], int] | None = None,
        max_backup_keys: int = MAX_BACKUP_KEYS,
    ) -> None:
        """Register the sliding-window Lua script and initialize the bounded backup map."""
        self._redis = redis_client
        self._clock_ms = clock_ms
        self._max_backup_keys = max_backup_keys
        has_lua = redis_client is not None and hasattr(redis_client, "register_script")
        self._script = redis_client.register_script(RATE_LIMIT_SCRIPT_SRC) if has_lua else None
        # Bounded LRU map: key_id -> deque of request timestamps in ms
        self._local_windows: OrderedDict[int, deque[int]] = OrderedDict()

    def _now_ms(self) -> int:
        """Return current epoch milliseconds using the test clock override when set."""
        if self._clock_ms is not None:
            return int(self._clock_ms())
        return int(time.time() * 1000)

    def _now_arg(self) -> str:
        """Return the test clock override in epoch ms, or empty string to use Redis TIME."""
        return str(int(self._clock_ms())) if self._clock_ms is not None else ""

    def _check_local(self, key_id: int, rpm: int) -> tuple[bool, int, int]:
        """Run the same 60 s sliding-window check against bounded in-memory state."""
        now_ms = self._now_ms()
        cutoff = now_ms - WINDOW_MS

        window = self._local_windows.get(key_id)
        if window is None:
            if len(self._local_windows) >= self._max_backup_keys:
                self._local_windows.popitem(last=False)
            window = deque()
            self._local_windows[key_id] = window
        else:
            self._local_windows.move_to_end(key_id)

        while window and window[0] <= cutoff:
            window.popleft()

        count = len(window)
        if count >= rpm:
            oldest_ms = window[0] if window else now_ms
            remaining_ms = (oldest_ms + WINDOW_MS) - now_ms
            retry_after = max(1, math.ceil(remaining_ms / 1000.0))
            return False, count, retry_after

        window.append(now_ms)
        return True, count + 1, 0

    async def check(
        self,
        key_id: int,
        rpm: int,
        *,
        redis_state: dict[str, bool] | None = None,
    ) -> None:
        """Check and consume one RPM slot for ``key_id``, or raise 429 rate_limit_exceeded."""
        redis_ok = redis_state.get("ok", True) if redis_state is not None else True

        if self._script is not None and redis_ok:
            key = f"rl:{key_id}"
            member = f"{self._now_ms()}:{uuid.uuid4().hex[:12]}"
            try:
                async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                    res = await self._script(
                        keys=[key],
                        args=[self._now_arg(), str(rpm), member, str(WINDOW_MS)],
                    )
                allowed = int(res[0]) == 1
                used = int(res[1])
                retry_after = max(1, int(res[2])) if not allowed else 0
                if not allowed:
                    raise APIError(
                        429,
                        "rate_limit_exceeded",
                        f"Rate limit exceeded: {used}/{rpm} requests per minute. "
                        f"Retry after {retry_after}s.",
                        headers={"Retry-After": str(retry_after)},
                    )
                return
            except APIError:
                raise
            except Exception as exc:  # noqa: BLE001 - fall back to local window if Redis is down/slow
                if redis_state is not None:
                    redis_state["ok"] = False
                logger.warning("Rate limit Redis failed (%s); using local backup", type(exc).__name__)

        allowed, used, retry_after = self._check_local(key_id, rpm)
        if not allowed:
            raise APIError(
                429,
                "rate_limit_exceeded",
                f"Rate limit exceeded: {used}/{rpm} requests per minute. "
                f"Retry after {retry_after}s.",
                headers={"Retry-After": str(retry_after)},
            )
