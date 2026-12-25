"""API key authentication for the gateway.

Lookup order, fastest first:
    1. In-process dictionary (5 seconds)
    2. Redis (60 seconds)
    3. Postgres, the source of truth

Only the SHA-256 hash of a key is cached or queried. The raw key is never stored
or logged.

Trade-off: caching keeps authentication fast, but a revoked key can keep working
until its cached entries expire.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

from shared.schemas import APIError
from shared.security import hash_api_key

logger = logging.getLogger(__name__)

IN_PROCESS_TTL_S = 5.0
REDIS_TTL_S = 60


@dataclass(frozen=True)
class AuthContext:
    """The authenticated key and its team's settings. Never contains the raw key.

    Money is in integer micro-rupees: 1 rupee = 1,000,000. ``token_budget`` is None
    when the team has no token limit.
    """

    key_id: int
    team_id: int
    team_name: str
    rpm: int
    budget_micro_inr: int
    token_budget: int | None
    blocked_topics: list[str]
    cache_enabled: bool
    cache_threshold: float
    cache_ttl_s: int
    default_route_id: int | None


def extract_bearer_token(authorization: str | None) -> str:
    """Return the key from an ``Authorization: Bearer <key>`` header.

    Raises:
        APIError: 401 ``invalid_api_key`` if the header is missing or malformed.
    """
    if not authorization:
        raise APIError(401, "invalid_api_key", "Missing Authorization header.")
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise APIError(401, "invalid_api_key", "Invalid Authorization header format.")
    return parts[1].strip()


class KeyAuthenticator:
    """Checks API keys and remembers recent results for a few seconds.

    One instance is shared by all requests in a gateway process.
    """

    def __init__(self, in_process_ttl_s: float = IN_PROCESS_TTL_S) -> None:
        """Start with an empty cache whose entries live for ``in_process_ttl_s`` seconds."""
        self._ttl_s = in_process_ttl_s
        # Maps key_hash -> (expires_monotonic, AuthContext)
        self._local_cache: dict[str, tuple[float, AuthContext]] = {}

    def clear_local_cache(self) -> None:
        """Forget every key cached in this process. Redis is not affected."""
        self._local_cache.clear()

    async def authenticate(
        self,
        authorization: str | None,
        *,
        redis_client: Any,
        db_pool: Any,
    ) -> AuthContext:
        """Validate an Authorization header and return the caller's key and team settings.

        Checks the in-process cache, then Redis, then Postgres. A Redis failure is logged
        and skipped, because Postgres can still answer.

        Raises:
            APIError: 401 ``invalid_api_key`` if the key is missing, unknown or revoked.
            APIError: 503 ``service_unavailable`` if Postgres is needed but unreachable.
                This is not a 401, because the key itself may be perfectly valid.
        """
        raw_key = extract_bearer_token(authorization)
        key_hash = hash_api_key(raw_key)
        now = time.monotonic()

        # 1. In-process 5 s cache
        cached = self._local_cache.get(key_hash)
        if cached is not None:
            expires_at, ctx = cached
            if now < expires_at:
                return ctx
            self._local_cache.pop(key_hash, None)

        # 2. Redis cache (60 s TTL) - fall back to Postgres if Redis is down
        redis_key = f"cfg:key:{key_hash}"
        if redis_client is not None:
            try:
                raw_json = await redis_client.get(redis_key)
                if raw_json is not None:
                    data = json.loads(raw_json)
                    ctx = AuthContext(**data)
                    self._local_cache[key_hash] = (now + self._ttl_s, ctx)
                    return ctx
            except Exception as exc:  # noqa: BLE001 - never fail auth if Redis is down
                logger.warning("Redis auth cache lookup failed (%s); falling back to Postgres", type(exc).__name__)

        # 3. Postgres lookup
        if db_pool is None:
            raise APIError(503, "service_unavailable", "Authentication backend is unavailable.")

        try:
            async with db_pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT
                        k.id AS key_id,
                        k.team_id,
                        k.rpm,
                        k.revoked_at,
                        t.name AS team_name,
                        t.budget_micro_inr,
                        t.token_budget,
                        t.blocked_topics,
                        t.cache_enabled,
                        t.cache_threshold,
                        t.cache_ttl_s,
                        t.default_route_id
                    FROM api_keys k
                    JOIN teams t ON t.id = k.team_id
                    WHERE k.key_hash = $1
                    """,
                    key_hash,
                )
        except Exception as exc:  # noqa: BLE001 - never return 401 when DB is down
            logger.warning("Postgres auth lookup failed (%s)", type(exc).__name__)
            raise APIError(
                503,
                "service_unavailable",
                "Authentication backend is temporarily unavailable.",
            ) from exc

        if row is None or row["revoked_at"] is not None:
            raise APIError(401, "invalid_api_key", "Invalid or revoked API key.")

        ctx = AuthContext(
            key_id=int(row["key_id"]),
            team_id=int(row["team_id"]),
            team_name=str(row["team_name"]),
            rpm=int(row["rpm"]),
            budget_micro_inr=int(row["budget_micro_inr"]),
            token_budget=int(row["token_budget"]) if row["token_budget"] is not None else None,
            blocked_topics=list(row["blocked_topics"] or []),
            cache_enabled=bool(row["cache_enabled"]),
            cache_threshold=float(row["cache_threshold"]),
            cache_ttl_s=int(row["cache_ttl_s"]),
            default_route_id=(
                int(row["default_route_id"]) if row["default_route_id"] is not None else None
            ),
        )

        # Populate Redis (best-effort) and local cache. Neither stores the raw key.
        if redis_client is not None:
            try:
                await redis_client.set(redis_key, json.dumps(asdict(ctx)), ex=REDIS_TTL_S)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Redis auth cache write failed (%s)", type(exc).__name__)

        self._local_cache[key_hash] = (now + self._ttl_s, ctx)
        return ctx
