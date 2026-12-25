"""API key authentication for the gateway.

Lookup order, fastest first:
    1. In-process dictionary (5 seconds)
    2. Redis (60 seconds, 250 ms timeout)
    3. Postgres, the source of truth

Only the SHA-256 hash of a key is cached or queried. The raw key is never stored
or logged. The team's routes are loaded in the same Postgres query and cached with
the key context, so routing requires zero extra database queries per request.

Trade-off: caching keeps authentication fast, but a revoked key can keep working
until its cached entries expire.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from shared.db import db_connection
from shared.schemas import APIError
from shared.security import hash_api_key

logger = logging.getLogger(__name__)

IN_PROCESS_TTL_S = 5.0
REDIS_TTL_S = 60
REDIS_OP_TIMEOUT_S = 0.25
AUTH_DB_TIMEOUT_S = 3.0


@dataclass(frozen=True)
class RouteConfig:
    """One routing policy owned by a team."""

    id: int
    name: str
    policy: str
    allowed_models: list[str] | None = None


@dataclass(frozen=True)
class AuthContext:
    """The authenticated key and its team's settings. Never contains the raw key.

    Money is in integer micro-rupees: 1 rupee = 1,000,000. ``token_budget`` is None
    when the team has no token limit. ``pin_model`` marks a key made for an eval run: only
    the requested model may answer.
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
    routes: list[RouteConfig] = field(default_factory=list)
    pin_model: bool = False


def _parse_routes(raw_routes: Any) -> list[RouteConfig]:
    """Convert a JSON string or list of route dicts from Postgres into RouteConfig objects."""
    if not raw_routes:
        return []
    if isinstance(raw_routes, str):
        try:
            raw_routes = json.loads(raw_routes)
        except ValueError:
            return []
    if not isinstance(raw_routes, list):
        return []
    parsed: list[RouteConfig] = []
    for item in raw_routes:
        if isinstance(item, RouteConfig):
            parsed.append(item)
        elif isinstance(item, dict) and "id" in item and "name" in item and "policy" in item:
            allowed = item.get("allowed_models")
            parsed.append(
                RouteConfig(
                    id=int(item["id"]),
                    name=str(item["name"]),
                    policy=str(item["policy"]),
                    allowed_models=list(allowed) if allowed is not None else None,
                )
            )
    return parsed


def _auth_context_from_dict(data: dict[str, Any]) -> AuthContext:
    """Rebuild AuthContext from cached Redis JSON; raise ValueError on old/malformed entries."""
    if not isinstance(data, dict) or "routes" not in data or not isinstance(data["routes"], list):
        raise ValueError("Cached auth entry is missing routes or malformed.")
    routes: list[RouteConfig] = []
    for item in data["routes"]:
        if not isinstance(item, dict) or not {"id", "name", "policy"}.issubset(item.keys()):
            raise ValueError("Cached route entry is malformed.")
        allowed = item.get("allowed_models")
        if allowed is not None and not isinstance(allowed, list):
            raise ValueError("Cached route allowed_models is malformed.")
        routes.append(
            RouteConfig(
                id=int(item["id"]),
                name=str(item["name"]),
                policy=str(item["policy"]),
                allowed_models=list(allowed) if allowed is not None else None,
            )
        )
    return AuthContext(
        key_id=int(data["key_id"]),
        team_id=int(data["team_id"]),
        team_name=str(data["team_name"]),
        rpm=int(data["rpm"]),
        budget_micro_inr=int(data["budget_micro_inr"]),
        token_budget=int(data["token_budget"]) if data.get("token_budget") is not None else None,
        blocked_topics=list(data.get("blocked_topics") or []),
        cache_enabled=bool(data["cache_enabled"]),
        cache_threshold=float(data["cache_threshold"]),
        cache_ttl_s=int(data["cache_ttl_s"]),
        default_route_id=(
            int(data["default_route_id"]) if data.get("default_route_id") is not None else None
        ),
        routes=routes,
        pin_model=bool(data.get("pin_model", False)),
    )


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
        redis_state: dict[str, bool] | None = None,
    ) -> AuthContext:
        """Validate an Authorization header and return the caller's key, team and routes.

        Checks the in-process cache, then Redis (250 ms timeout), then Postgres. A Redis
        failure or timeout is logged and skipped so Postgres can still answer; if
        ``redis_state`` is provided, ``redis_state["ok"]`` is set to False so the rest
        of the request skips Redis too.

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

        # 2. Redis cache (60 s TTL, 250 ms timeout) - fall back to Postgres on error/malformed entry
        redis_key = f"cfg:key:{key_hash}"
        redis_ok = redis_state.get("ok", True) if redis_state is not None else True
        if redis_client is not None and redis_ok:
            try:
                async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                    raw_json = await redis_client.get(redis_key)
                if raw_json is not None:
                    try:
                        ctx = _auth_context_from_dict(json.loads(raw_json))
                        self._local_cache[key_hash] = (now + self._ttl_s, ctx)
                        return ctx
                    except Exception as parse_exc:  # noqa: BLE001 - reload old/corrupt entry from DB
                        logger.warning(
                            "Cached auth entry invalid (%s); reloading from Postgres",
                            type(parse_exc).__name__,
                        )
            except Exception as exc:  # noqa: BLE001 - never fail auth if Redis is down/slow
                redis_ok = False
                if redis_state is not None:
                    redis_state["ok"] = False
                logger.warning(
                    "Redis auth cache lookup failed (%s); falling back to Postgres",
                    type(exc).__name__,
                )

        # 3. Postgres lookup (fetches key, team, and all team routes in one query)
        if db_pool is None:
            raise APIError(503, "service_unavailable", "Authentication backend is unavailable.")

        try:
            async with db_connection(db_pool, AUTH_DB_TIMEOUT_S) as conn:
                row = await conn.fetchrow(
                    """
                    SELECT
                        k.id AS key_id,
                        k.team_id,
                        k.rpm,
                        k.revoked_at,
                        k.pin_model,
                        t.name AS team_name,
                        t.budget_micro_inr,
                        t.token_budget,
                        t.blocked_topics,
                        t.cache_enabled,
                        t.cache_threshold,
                        t.cache_ttl_s,
                        t.default_route_id,
                        COALESCE(
                            (
                                SELECT json_agg(
                                    json_build_object(
                                        'id', r.id,
                                        'name', r.name,
                                        'policy', r.policy,
                                        'allowed_models', r.allowed_models
                                    )
                                    ORDER BY r.id
                                )
                                FROM routes r
                                WHERE r.team_id = t.id
                            ),
                            '[]'::json
                        ) AS routes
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

        raw_routes = row["routes"] if "routes" in row else []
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
            routes=_parse_routes(raw_routes),
            pin_model=bool(row.get("pin_model", False)),
        )

        # Populate Redis (best-effort, 250 ms cap) and local cache. Neither stores the raw key.
        if redis_client is not None and redis_ok:
            try:
                async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                    await redis_client.set(redis_key, json.dumps(asdict(ctx)), ex=REDIS_TTL_S)
            except Exception as exc:  # noqa: BLE001
                if redis_state is not None:
                    redis_state["ok"] = False
                logger.warning("Redis auth cache write failed (%s)", type(exc).__name__)

        self._local_cache[key_hash] = (now + self._ttl_s, ctx)
        return ctx
