"""Read-only Streamable HTTP MCP server mounted at ``/mcp`` on the control service.

Uses the official ``mcp`` package in stateless JSON mode so both ``2026-07-28`` and
``2025-11-25`` clients work through the buffering gateway proxy. Every request requires a
Bearer token (``MCP_ADMIN_TOKEN`` or an active team API key) and is rate-limited per
hashed token before any MCP protocol handler runs.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import math
import time
from collections.abc import AsyncIterator, Callable
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from starlette.datastructures import Headers
from starlette.types import Receive, Scope, Send

from shared.config import Settings
from shared.db import db_connection
from shared.schemas import error_response
from shared.security import hash_api_key

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")
MICRO_INR_PER_INR = Decimal(1_000_000)
MCP_DB_TIMEOUT_S = 5.0
MCP_REDIS_TIMEOUT_S = 0.5
MCP_RPM_LIMIT = 60
MCP_FALLBACK_RPM_LIMIT = 20
MAX_TEAMS = 50
VALID_PERIODS: frozenset[str] = frozenset({"today", "yesterday", "last_7_days", "this_month"})
READ_ONLY_ANNOTATIONS = ToolAnnotations(
    read_only_hint=True,
    destructive_hint=False,
    idempotent_hint=True,
    open_world_hint=False,
)

KEY_LOOKUP_SQL = (
    "SELECT k.team_id, k.revoked_at, t.name AS team_name "
    "FROM api_keys k JOIN teams t ON t.id = k.team_id WHERE k.key_hash = $1"
)
TEAM_BY_NAME_SQL = "SELECT id, name FROM teams WHERE name = $1"

SPEND_BY_TEAM_SQL = """
SELECT tr.team_id, COALESCE(t.name, '(deleted team)') AS team_name,
       COUNT(*)::bigint AS requests,
       COALESCE(SUM(tr.input_tokens), 0)::bigint AS input_tokens,
       COALESCE(SUM(tr.output_tokens), 0)::bigint AS output_tokens,
       COALESCE(SUM(tr.cost_micro_inr), 0)::bigint AS spend_micro_inr
FROM traces tr
LEFT JOIN teams t ON t.id = tr.team_id
WHERE tr.ts >= $1 AND tr.ts < $2 AND ($3::bigint IS NULL OR tr.team_id = $3)
GROUP BY tr.team_id, t.name
ORDER BY spend_micro_inr DESC, requests DESC, COALESCE(t.name, '(deleted team)') ASC
LIMIT $4
"""

USAGE_SUMMARY_SQL = """
SELECT COUNT(*)::bigint AS total_requests,
       COUNT(*) FILTER (WHERE status >= 200 AND status < 300)::bigint AS ok_requests,
       COUNT(*) FILTER (WHERE status >= 400 AND status < 500 AND status != 499)::bigint AS rejected_4xx,
       COUNT(*) FILTER (WHERE status = 499)::bigint AS disconnected_499,
       COUNT(*) FILTER (WHERE status >= 500)::bigint AS error_5xx,
       COUNT(*) FILTER (WHERE status != 499)::bigint AS non_499_requests,
       COALESCE(SUM(input_tokens), 0)::bigint AS input_tokens,
       COALESCE(SUM(output_tokens), 0)::bigint AS output_tokens,
       COALESCE(SUM(cost_micro_inr), 0)::bigint AS total_spend_micro_inr,
       percentile_cont(0.50) WITHIN GROUP (ORDER BY latency_ms)
           FILTER (WHERE status >= 200 AND status < 300) AS p50_latency_ms,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)
           FILTER (WHERE status >= 200 AND status < 300) AS p95_latency_ms,
       COUNT(*) FILTER (WHERE cache_status = 'HIT')::bigint AS cache_hits,
       COUNT(*) FILTER (WHERE cache_status = 'MISS')::bigint AS cache_misses,
       COUNT(*) FILTER (WHERE cache_status = 'BYPASS')::bigint AS cache_bypasses
FROM traces
WHERE ts >= $1 AND ts < $2 AND ($3::bigint IS NULL OR team_id = $3)
"""

MODEL_USAGE_SQL = """
SELECT COALESCE(provider, '(none)') AS provider,
       COALESCE(model, '(none)') AS model,
       COUNT(*)::bigint AS requests,
       COUNT(*) FILTER (WHERE status >= 200 AND status < 300)::bigint AS ok_requests,
       COUNT(*) FILTER (WHERE status >= 500)::bigint AS error_5xx,
       COUNT(*) FILTER (WHERE status != 499)::bigint AS non_499_requests,
       COALESCE(SUM(input_tokens), 0)::bigint AS input_tokens,
       COALESCE(SUM(output_tokens), 0)::bigint AS output_tokens,
       COALESCE(SUM(cost_micro_inr), 0)::bigint AS spend_micro_inr
FROM traces
WHERE ts >= $1 AND ts < $2
  AND (provider IS NOT NULL OR model IS NOT NULL)
  AND ($3::bigint IS NULL OR team_id = $3)
GROUP BY COALESCE(provider, '(none)'), COALESCE(model, '(none)')
ORDER BY requests DESC, spend_micro_inr DESC, provider ASC, model ASC
"""


@dataclass(frozen=True)
class MCPCaller:
    """Verified caller identity bound to one inbound MCP HTTP request."""

    is_admin: bool
    team_id: int | None
    team_name: str | None
    token_hash: str


_current_caller: ContextVar[MCPCaller | None] = ContextVar("mcp_caller", default=None)


def micro_inr_to_rupees(micro_inr: int | None) -> str:
    """Convert integer micro-rupees to an exact 6-decimal rupee string."""
    return f"{(Decimal(int(micro_inr or 0)) / MICRO_INR_PER_INR):.6f}"


def resolve_ist_period(
    period: str, *, now_utc: datetime | None = None
) -> tuple[datetime, datetime, datetime, datetime]:
    """Resolve an India-time period into ``(start_utc, end_utc, start_ist, end_ist)``.

    Start is included and end is excluded so adjacent days never overlap.
    """
    if not isinstance(period, str) or period not in VALID_PERIODS:
        raise ToolError(f"Invalid period {period!r}. Choose one of: {', '.join(sorted(VALID_PERIODS))}.")
    now_ist = (now_utc or datetime.now(timezone.utc)).astimezone(IST)
    today = datetime(now_ist.year, now_ist.month, now_ist.day, tzinfo=IST)
    if period == "today":
        start_ist, end_ist = today, today + timedelta(days=1)
    elif period == "yesterday":
        start_ist, end_ist = today - timedelta(days=1), today
    elif period == "last_7_days":
        start_ist, end_ist = today - timedelta(days=6), today + timedelta(days=1)
    else:
        start_ist = datetime(now_ist.year, now_ist.month, 1, tzinfo=IST)
        next_y, next_m = (now_ist.year + 1, 1) if now_ist.month == 12 else (now_ist.year, now_ist.month + 1)
        end_ist = datetime(next_y, next_m, 1, tzinfo=IST)
    return start_ist.astimezone(timezone.utc), end_ist.astimezone(timezone.utc), start_ist, end_ist


def build_transport_security(settings: Settings) -> TransportSecuritySettings:
    """Allow internal proxy Host values while rejecting any foreign Origin header with 403."""
    hosts = [
        "localhost", "localhost:*", "127.0.0.1", "127.0.0.1:*", "[::1]", "[::1]:*",
        "control", "control:*", "control.railway.internal", "control.railway.internal:*",
        "testserver", "testserver:*",
    ]
    parsed = urlparse(settings.control_url)
    if parsed.hostname:
        hosts.extend([parsed.hostname, f"{parsed.hostname}:*"])
    # Requests without an Origin header pass; foreign Origin headers are rejected with 403.
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        validate_host=True,
        allowed_hosts=list(dict.fromkeys(hosts)),
        validate_origin=True,
        allowed_origins=[],
    )


class MCPRateLimiter:
    """Per-token 60 RPM limiter backed by Redis (storing only token hashes) with memory fallback."""

    def __init__(
        self,
        *,
        get_redis: Callable[[], Any],
        clock_fn: Callable[[], float] = time.time,
        rpm_limit: int = MCP_RPM_LIMIT,
        fallback_rpm_limit: int = MCP_FALLBACK_RPM_LIMIT,
    ) -> None:
        """Store Redis lookup callback, clock, and per-minute caps."""
        self._get_redis = get_redis
        self._clock = clock_fn
        self.rpm_limit = max(1, int(rpm_limit))
        self.fallback_rpm_limit = max(1, int(fallback_rpm_limit))
        self._mem: dict[str, tuple[int, float]] = {}

    async def check(self, token_hash: str) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_s)`` for ``token_hash`` in the current minute."""
        now = float(self._clock())
        minute_slot = int(now // 60)
        retry_after = max(1, int(math.ceil((minute_slot + 1) * 60 - now)))
        key = f"mcp:rl:{token_hash}:{minute_slot}"

        redis_client = self._get_redis()
        if redis_client is not None:
            try:
                async with asyncio.timeout(MCP_REDIS_TIMEOUT_S):
                    count = int(await redis_client.incr(key))
                    if count == 1 and hasattr(redis_client, "expire"):
                        await redis_client.expire(key, retry_after + 60)
                return (count <= self.rpm_limit), (0 if count <= self.rpm_limit else retry_after)
            except Exception as exc:  # noqa: BLE001
                logger.warning("MCP Redis rate-limit fallback (%s)", type(exc).__name__)

        for old_key in [k for k, (_, exp) in self._mem.items() if exp <= now]:
            self._mem.pop(old_key, None)
        count, exp = self._mem.get(key, (0, now + retry_after))
        if count + 1 > self.fallback_rpm_limit:
            return False, retry_after
        self._mem[key] = (count + 1, exp)
        return True, 0


def _extract_bearer_token(headers: Headers) -> str | None:
    """Extract a Bearer token from ``Authorization``, returning None if missing or malformed."""
    raw = headers.get("authorization")
    if not raw:
        return None
    parts = raw.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token if token and not any(ch.isspace() for ch in token) else None


def _same_secret_bytes(given: str, expected: str) -> bool:
    """Compare secrets as UTF-8 bytes in constant time so non-ASCII input never raises."""
    return hmac.compare_digest(
        given.encode("utf-8", errors="replace"),
        expected.encode("utf-8", errors="replace"),
    )


def _require_caller() -> MCPCaller:
    """Return the verified caller bound to the current request context."""
    caller = _current_caller.get()
    if caller is None:
        raise ToolError("Caller authentication context is missing.")
    return caller


def _ratio(num: int, den: int) -> float:
    """Return ``num / den`` rounded to 6 decimals, or ``0.0`` when ``den`` is zero."""
    return round(num / den, 6) if den > 0 else 0.0


class ControlMCPRuntime:
    """Owns the MCP server, Streamable HTTP session manager, and auth/rate-limit ASGI handler."""

    def __init__(
        self,
        *,
        settings: Settings,
        get_db_pool: Callable[[], Any],
        get_redis: Callable[[], Any],
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        """Create the read-only MCP server and stateless JSON session manager."""
        self._settings = settings
        self._get_db_pool = get_db_pool
        self._clock_fn = clock_fn
        self.rate_limiter = MCPRateLimiter(get_redis=get_redis, clock_fn=clock_fn)
        self.mcp = self._build_mcp_server()
        self.session_manager = StreamableHTTPSessionManager(
            app=self.mcp._lowlevel_server,  # noqa: SLF001 - share control's lifespan directly
            json_response=True,
            stateless=True,
            security_settings=build_transport_security(settings),
        )

    @contextlib.asynccontextmanager
    async def run(self) -> AsyncIterator[None]:
        """Start and stop the MCP session manager inside control's lifespan."""
        async with self.session_manager.run():
            yield

    async def _run_readonly(self, callback: Callable[[Any], Any]) -> Any:
        """Run ``callback(conn)`` inside a bounded ``READ ONLY`` Postgres transaction."""
        db_pool = self._get_db_pool()
        if db_pool is None:
            raise ToolError("Database is temporarily unavailable.")
        try:
            async with db_connection(db_pool, MCP_DB_TIMEOUT_S) as conn:
                async with conn.transaction(readonly=True):
                    return await callback(conn)
        except ToolError:
            raise
        except TimeoutError as exc:
            raise ToolError("Database query timed out.") from exc
        except Exception as exc:  # noqa: BLE001 - never leak DSN or SQL internals
            logger.warning("MCP read-only query failed (%s)", type(exc).__name__)
            raise ToolError("Database is temporarily unavailable.") from exc

    def _now_utc(self) -> datetime:
        """Return the current UTC datetime from the configured clock."""
        return datetime.fromtimestamp(float(self._clock_fn()), tz=timezone.utc)

    def _build_mcp_server(self) -> MCPServer[Any]:
        """Register the three read-only analytics tools on an ``MCPServer``."""
        server = MCPServer(
            name="tomato-ai-platform",
            title="Tomato AI Platform Analytics",
            instructions=(
                "Read-only usage and spend analytics for Tomato AI Platform. "
                "Periods use Asia/Kolkata time with start included and end excluded."
            ),
            log_level=None,
            subscriptions=False,
        )

        @server.tool(annotations=READ_ONLY_ANNOTATIONS, structured_output=True)
        async def get_spend_by_team(period: str, limit: int = 10) -> dict[str, Any]:
            """Return teams ordered by spend (highest first) with rupees, requests, tokens, and ties."""
            caller = _require_caller()
            if isinstance(limit, bool) or not isinstance(limit, int) or not (1 <= limit <= MAX_TEAMS):
                raise ToolError(f"limit must be an integer between 1 and {MAX_TEAMS}.")
            start_utc, end_utc, start_ist, end_ist = resolve_ist_period(period, now_utc=self._now_utc())
            team_scope = None if caller.is_admin else caller.team_id
            # Fetch more than asked, so a tie is reported even when limit cuts through it.
            rows = await self._run_readonly(
                lambda conn: conn.fetch(
                    SPEND_BY_TEAM_SQL, start_utc, end_utc, team_scope, MAX_TEAMS + 1
                )
            )
            spend_counts: dict[int, int] = {}
            for row in rows or []:
                val = int(row["spend_micro_inr"] or 0)
                spend_counts[val] = spend_counts.get(val, 0) + 1

            teams: list[dict[str, Any]] = []
            prev_spend: int | None = None
            rank = 0
            for idx, row in enumerate(rows or [], start=1):
                spend_micro = int(row["spend_micro_inr"] or 0)
                if prev_spend is None or spend_micro != prev_spend:
                    rank, prev_spend = idx, spend_micro
                in_tok, out_tok = int(row["input_tokens"] or 0), int(row["output_tokens"] or 0)
                teams.append({
                    "rank": rank, "tied": spend_counts[spend_micro] > 1,
                    "team_id": int(row["team_id"]) if row["team_id"] is not None else None,
                    "team_name": str(row["team_name"]),
                    "spend_inr": micro_inr_to_rupees(spend_micro),
                    "requests": int(row["requests"] or 0),
                    "input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok,
                })
            top_teams = [t["team_name"] for t in teams if t["rank"] == 1]
            return {
                "period": period, "timezone": "Asia/Kolkata",
                "start": start_ist.isoformat(), "end": end_ist.isoformat(),
                "scope": "all_teams" if caller.is_admin else "team",
                "limit": limit, "has_top_tie": len(top_teams) > 1,
                "top_teams": top_teams, "teams": teams[:limit],
            }

        @server.tool(annotations=READ_ONLY_ANNOTATIONS, structured_output=True)
        async def get_usage_summary(period: str, team: str | None = None) -> dict[str, Any]:
            """Return requests, error rate, p50/p95 latency, tokens, spend, and cache hits."""
            caller = _require_caller()
            start_utc, end_utc, start_ist, end_ist = resolve_ist_period(period, now_utc=self._now_utc())
            if team is not None and not isinstance(team, str):
                raise ToolError("team must be a string or omitted.")
            requested_team = team.strip() if isinstance(team, str) and team.strip() else None

            if not caller.is_admin:
                # Reject before touching Postgres so another team's existence is never revealed.
                if requested_team is not None and requested_team != (caller.team_name or ""):
                    raise ToolError("Team keys can only query their own team's usage.")

            async def _query(conn: Any) -> tuple[Any, str | None]:
                """Resolve any admin-requested team name and fetch summary metrics."""
                tid = None if caller.is_admin else caller.team_id
                tname = None if caller.is_admin else caller.team_name
                if caller.is_admin and requested_team is not None:
                    t_row = await conn.fetchrow(TEAM_BY_NAME_SQL, requested_team)
                    if t_row is None:
                        raise ToolError(f"Unknown team: {requested_team}")
                    tid, tname = int(t_row["id"]), str(t_row["name"])
                return await conn.fetchrow(USAGE_SUMMARY_SQL, start_utc, end_utc, tid), tname

            row, resolved_name = await self._run_readonly(_query)
            non_499 = int(row["non_499_requests"] or 0) if row else 0
            err_5xx = int(row["error_5xx"] or 0) if row else 0
            hits = int(row["cache_hits"] or 0) if row else 0
            misses = int(row["cache_misses"] or 0) if row else 0
            in_tok = int(row["input_tokens"] or 0) if row else 0
            out_tok = int(row["output_tokens"] or 0) if row else 0
            p50 = round(float(row["p50_latency_ms"]), 2) if row and row["p50_latency_ms"] is not None else None
            p95 = round(float(row["p95_latency_ms"]), 2) if row and row["p95_latency_ms"] is not None else None
            return {
                "period": period, "timezone": "Asia/Kolkata",
                "start": start_ist.isoformat(), "end": end_ist.isoformat(),
                "scope": "all_teams" if (caller.is_admin and resolved_name is None) else "team",
                "team_name": resolved_name,
                "requests": int(row["total_requests"] or 0) if row else 0,
                "ok_requests": int(row["ok_requests"] or 0) if row else 0,
                "rejected_4xx": int(row["rejected_4xx"] or 0) if row else 0,
                "disconnected_499": int(row["disconnected_499"] or 0) if row else 0,
                "error_5xx": err_5xx, "error_rate": _ratio(err_5xx, non_499),
                "p50_latency_ms": p50, "p95_latency_ms": p95,
                "input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok,
                "spend_inr": micro_inr_to_rupees(row["total_spend_micro_inr"] if row else 0),
                "cache_hits": hits, "cache_misses": misses,
                "cache_bypasses": int(row["cache_bypasses"] or 0) if row else 0,
                "cache_hit_rate": _ratio(hits, hits + misses),
            }

        @server.tool(annotations=READ_ONLY_ANNOTATIONS, structured_output=True)
        async def get_model_usage(period: str) -> dict[str, Any]:
            """Return requests, tokens, spend, and error rate grouped by provider and model."""
            caller = _require_caller()
            start_utc, end_utc, start_ist, end_ist = resolve_ist_period(period, now_utc=self._now_utc())
            team_scope = None if caller.is_admin else caller.team_id
            rows = await self._run_readonly(
                lambda conn: conn.fetch(MODEL_USAGE_SQL, start_utc, end_utc, team_scope)
            )
            models = []
            for row in rows or []:
                in_tok, out_tok = int(row["input_tokens"] or 0), int(row["output_tokens"] or 0)
                err_5xx, non_499 = int(row["error_5xx"] or 0), int(row["non_499_requests"] or 0)
                models.append({
                    "provider": str(row["provider"]), "model": str(row["model"]),
                    "requests": int(row["requests"] or 0),
                    "ok_requests": int(row["ok_requests"] or 0),
                    "error_5xx": err_5xx, "error_rate": _ratio(err_5xx, non_499),
                    "input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok,
                    "spend_inr": micro_inr_to_rupees(row["spend_micro_inr"]),
                })
            return {
                "period": period, "timezone": "Asia/Kolkata",
                "start": start_ist.isoformat(), "end": end_ist.isoformat(),
                "scope": "all_teams" if caller.is_admin else "team",
                "models": models,
            }

        return server

    async def _authenticate(self, headers: Headers) -> tuple[MCPCaller | None, Any]:
        """Verify Bearer auth before MCP runs; return ``(caller, error_response)``."""
        raw_token = _extract_bearer_token(headers)
        if raw_token is None:
            return None, error_response(401, "invalid_api_key", "Missing or invalid Bearer token.")
        admin_secret = (
            self._settings.mcp_admin_token.get_secret_value().strip()
            if self._settings.mcp_admin_token is not None
            else ""
        )
        if admin_secret and _same_secret_bytes(raw_token, admin_secret):
            return MCPCaller(True, None, None, hash_api_key(raw_token)), None

        db_pool = self._get_db_pool()
        if db_pool is None:
            return None, error_response(503, "service_unavailable", "Database is unavailable.")
        key_hash = hash_api_key(raw_token)
        try:
            async with db_connection(db_pool, MCP_DB_TIMEOUT_S) as conn:
                async with conn.transaction(readonly=True):
                    row = await conn.fetchrow(KEY_LOOKUP_SQL, key_hash)
        except Exception as exc:  # noqa: BLE001 - never log token or DSN
            logger.warning("MCP auth database lookup failed (%s)", type(exc).__name__)
            return None, error_response(503, "service_unavailable", "Database is unavailable.")
        if row is None or row["revoked_at"] is not None:
            return None, error_response(401, "invalid_api_key", "Invalid or revoked API key.")
        return MCPCaller(False, int(row["team_id"]), str(row["team_name"]), key_hash), None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """ASGI handler mounted at ``/mcp``: auth -> rate limit -> MCP transport."""
        caller, err_resp = await self._authenticate(Headers(scope=scope))
        if err_resp is not None or caller is None:
            await err_resp(scope, receive, send)
            return
        allowed, retry_after = await self.rate_limiter.check(caller.token_hash)
        if not allowed:
            resp = error_response(
                429,
                "rate_limit_exceeded",
                f"MCP rate limit exceeded. Try again in {retry_after} seconds.",
                headers={"Retry-After": str(retry_after)},
            )
            await resp(scope, receive, send)
            return
        ctx_token = _current_caller.set(caller)
        try:
            await self.session_manager.handle_request(scope, receive, send)
        finally:
            _current_caller.reset(ctx_token)
