"""Server-rendered login, observability dashboard, and trace explorer routes under ``/admin``.

All metrics are calculated inside Postgres using fixed, parameterised queries bounded by
the selected time range and a 5-second ``db_connection`` timeout. Jinja2 autoescaping is
enabled unconditionally and every response carries a strict ``Content-Security-Policy``
(``default-src 'none'``) so untrusted user text inside traces can never execute as HTML or
JavaScript. No automatic polling or client-side framework is used so Neon can sleep.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape

from control.auth import (
    ADMIN_SECURITY_HEADERS,
    SESSION_COOKIE_NAME,
    AdminSession,
    clear_session_cookie,
    create_session_cookie_value,
    enabled_login_roles,
    is_https_request,
    issue_or_reuse_login_csrf,
    session_csrf_token,
    set_login_csrf_cookie,
    set_session_cookie,
    verify_login_csrf,
    verify_role_password,
    verify_session_cookie_value,
    verify_session_csrf,
)
from shared.db import db_connection
from shared.models import get_model_registry

logger = logging.getLogger(__name__)

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
IST = ZoneInfo("Asia/Kolkata")
MICRO_INR_PER_INR = 1_000_000
DASHBOARD_DB_TIMEOUT_S = 5.0
DASHBOARD_REDIS_TIMEOUT_S = 1.0
TRACES_PAGE_SIZE = 50
MAX_PG_INT32 = 2_147_483_647

DROPPED_TRACES_KEY = "traces:stats:dropped"
SKIPPED_TRACES_KEY = "traces:stats:skipped"

TIME_RANGES: dict[str, str] = {
    "1h": "Last hour",
    "24h": "Last 24 hours",
    "7d": "Last 7 days",
    "month": "This month (IST)",
}

SUMMARY_SQL = """
SELECT
    COUNT(*)::bigint AS total_requests,
    COUNT(*) FILTER (WHERE status >= 200 AND status < 300)::bigint AS ok_requests,
    COUNT(*) FILTER (WHERE status >= 400 AND status < 500 AND status != 499)::bigint AS rejected_4xx,
    COUNT(*) FILTER (WHERE status = 499)::bigint AS disconnected_499,
    COUNT(*) FILTER (WHERE status >= 500)::bigint AS error_5xx,
    COUNT(*) FILTER (WHERE status != 499)::bigint AS non_499_requests,
    COALESCE(SUM(cost_micro_inr), 0)::bigint AS total_spend_micro_inr,
    percentile_cont(0.50) WITHIN GROUP (ORDER BY latency_ms)
        FILTER (WHERE status >= 200 AND status < 300) AS p50_latency_ms,
    percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)
        FILTER (WHERE status >= 200 AND status < 300) AS p95_latency_ms,
    COUNT(*) FILTER (WHERE cache_status = 'HIT')::bigint AS cache_hits,
    COUNT(*) FILTER (WHERE cache_status = 'MISS')::bigint AS cache_misses,
    COUNT(*) FILTER (WHERE cache_status = 'BYPASS')::bigint AS cache_bypasses
FROM traces
WHERE ts >= $1 AND ts <= $2
"""

SPEND_BY_TEAM_SQL = """
SELECT
    tr.team_id,
    COALESCE(t.name, '(deleted team)') AS team_name,
    COUNT(*)::bigint AS requests,
    COALESCE(SUM(tr.input_tokens), 0)::bigint AS input_tokens,
    COALESCE(SUM(tr.output_tokens), 0)::bigint AS output_tokens,
    COALESCE(SUM(tr.cost_micro_inr), 0)::bigint AS spend_micro_inr
FROM traces tr
LEFT JOIN teams t ON t.id = tr.team_id
WHERE tr.ts >= $1 AND tr.ts <= $2
GROUP BY tr.team_id, t.name
ORDER BY spend_micro_inr DESC, requests DESC
"""

BY_MODEL_SQL = """
SELECT
    COALESCE(provider, '(none)') AS provider,
    COALESCE(model, '(none)') AS model,
    COUNT(*)::bigint AS requests,
    COUNT(*) FILTER (WHERE status >= 200 AND status < 300)::bigint AS ok_requests,
    COUNT(*) FILTER (WHERE status >= 500)::bigint AS errors_5xx,
    percentile_cont(0.50) WITHIN GROUP (ORDER BY latency_ms)
        FILTER (WHERE status >= 200 AND status < 300) AS p50_latency_ms,
    percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)
        FILTER (WHERE status >= 200 AND status < 300) AS p95_latency_ms
FROM traces
WHERE ts >= $1 AND ts <= $2
  AND (provider IS NOT NULL OR model IS NOT NULL)
GROUP BY COALESCE(provider, '(none)'), COALESCE(model, '(none)')
ORDER BY requests DESC, provider ASC, model ASC
"""

TEAMS_LIST_SQL = """
SELECT id, name FROM teams ORDER BY name ASC, id ASC
"""

TRACES_LIST_SQL = """
SELECT
    tr.id,
    tr.ts,
    tr.team_id,
    COALESCE(t.name, '(deleted)') AS team_name,
    tr.trace_group,
    tr.route,
    tr.policy,
    tr.requested_model,
    tr.provider,
    tr.model,
    tr.status,
    tr.error_code,
    tr.input_tokens,
    tr.output_tokens,
    tr.cost_micro_inr,
    tr.latency_ms,
    tr.ttft_ms,
    tr.overhead_ms,
    tr.cache_status,
    tr.fallback
FROM traces tr
LEFT JOIN teams t ON t.id = tr.team_id
WHERE ($1::bigint IS NULL OR tr.team_id = $1)
  AND ($2::integer IS NULL OR tr.status = $2)
  AND ($3::text IS NULL OR tr.provider = $3)
  AND ($4::text IS NULL OR tr.trace_group = $4)
ORDER BY tr.ts DESC, tr.id DESC
LIMIT 51 OFFSET $5
"""

TRACE_DETAIL_SQL = """
SELECT
    tr.id,
    tr.team_id,
    COALESCE(t.name, '(deleted)') AS team_name,
    tr.key_id,
    tr.trace_group,
    tr.ts,
    tr.route,
    tr.policy,
    tr.requested_model,
    tr.provider,
    tr.model,
    tr.prompt_name,
    tr.prompt_version,
    tr.status,
    tr.error_code,
    tr.input_tokens,
    tr.output_tokens,
    tr.usage_estimated,
    tr.cost_micro_inr,
    tr.latency_ms,
    tr.ttft_ms,
    tr.overhead_ms,
    tr.cache_status,
    tr.fallback,
    tr.attempts,
    tr.redacted_request,
    tr.redacted_response
FROM traces tr
LEFT JOIN teams t ON t.id = tr.team_id
WHERE tr.id = $1
"""


def _build_jinja_env() -> Environment:
    """Create the Jinja2 environment with strict HTML autoescaping enabled for all files."""
    env = Environment(
        loader=FileSystemLoader(str(TEMPLATES_DIR)),
        autoescape=select_autoescape(default=True, default_for_string=True),
    )
    env.filters["inr"] = format_inr
    env.filters["ist"] = format_ist
    env.filters["ms"] = format_ms
    env.filters["pct"] = format_pct
    return env


def format_inr(micro_inr: int | None) -> str:
    """Format integer micro-rupees into a readable ``₹`` amount."""
    val = int(micro_inr or 0)
    rupees = Decimal(val) / Decimal(MICRO_INR_PER_INR)
    if val == 0:
        return "₹0.00"
    if abs(val) >= 10_000:
        return f"₹{rupees:,.4f}".rstrip("0").rstrip(".") if "." in f"{rupees:.4f}" else f"₹{rupees:,}"
    return f"₹{rupees:.6f}"


def format_ist(dt: Any) -> str:
    """Format a UTC/aware ``datetime`` in ``Asia/Kolkata`` (IST) for human display."""
    if dt is None:
        return "—"
    if isinstance(dt, str):
        try:
            dt = datetime.fromisoformat(dt)
        except ValueError:
            return dt
    if isinstance(dt, datetime):
        aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        return aware.astimezone(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    return str(dt)


def format_ms(value: float | int | None) -> str:
    """Format a millisecond duration or percentile, showing ``—`` when absent."""
    if value is None:
        return "—"
    return f"{round(float(value)):,} ms"


def format_pct(ratio: float | None) -> str:
    """Format a ``0.0..1.0`` ratio as a percentage string."""
    if ratio is None:
        return "0.0%"
    return f"{float(ratio) * 100.0:.1f}%"


def resolve_time_range(
    range_key: str | None,
    *,
    now_utc: datetime | None = None,
) -> tuple[str, datetime, datetime]:
    """Resolve ``1h``, ``24h``, ``7d``, or ``month`` (IST) into ``(key, start_utc, end_utc)``."""
    key = range_key if range_key in TIME_RANGES else "24h"
    end_utc = now_utc or datetime.now(timezone.utc)
    if key == "1h":
        start_utc = end_utc - timedelta(hours=1)
    elif key == "7d":
        start_utc = end_utc - timedelta(days=7)
    elif key == "month":
        now_ist = end_utc.astimezone(IST)
        month_start_ist = datetime(now_ist.year, now_ist.month, 1, 0, 0, 0, tzinfo=IST)
        start_utc = month_start_ist.astimezone(timezone.utc)
    else:
        start_utc = end_utc - timedelta(hours=24)
    return key, start_utc, end_utc


async def parse_urlencoded_form(request: Request) -> dict[str, str]:
    """Parse an ``application/x-www-form-urlencoded`` body using stdlib ``urllib.parse``."""
    raw = (await request.body()).decode("utf-8", errors="replace")
    parsed = parse_qs(raw, keep_blank_values=True)
    return {k: (vals[0] if vals else "") for k, vals in parsed.items()}


def _html_response(html: str, *, status_code: int = 200, extra_headers: dict[str, str] | None = None) -> HTMLResponse:
    """Build an ``HTMLResponse`` carrying the mandatory ``ADMIN_SECURITY_HEADERS``."""
    headers = dict(ADMIN_SECURITY_HEADERS)
    if extra_headers:
        headers.update(extra_headers)
    return HTMLResponse(content=html, status_code=status_code, headers=headers)


def _current_session(request: Request) -> AdminSession | None:
    """Return the caller's verified ``AdminSession`` or None if logged out/invalid."""
    cfg = request.app.state.settings
    now_s = int(request.app.state.clock_fn())
    return verify_session_cookie_value(
        cfg,
        request.cookies.get(SESSION_COOKIE_NAME),
        now_s=now_s,
    )


def _render_login_page(
    request: Request,
    *,
    status_code: int = 200,
    error_message: str | None = None,
    selected_role: str = "admin",
    extra_headers: dict[str, str] | None = None,
) -> HTMLResponse:
    """Render the standalone login page and set its double-submit CSRF cookie."""
    cfg = request.app.state.settings
    jinja_env: Environment = request.app.state.jinja_env
    roles = enabled_login_roles(cfg)
    form_token, cookie_val = issue_or_reuse_login_csrf(cfg, request)
    template = jinja_env.get_template("login.html")
    html = template.render(
        enabled_roles=roles,
        selected_role=selected_role if selected_role in ("admin", "judge") else "admin",
        error_message=error_message,
        csrf_token=form_token,
    )
    resp = _html_response(html, status_code=status_code, extra_headers=extra_headers)
    set_login_csrf_cookie(resp, cookie_val, secure=is_https_request(request))
    return resp


async def _fetch_redis_telemetry(
    redis_client: Any,
    *,
    now_ms: int,
) -> tuple[list[dict[str, Any]], int, int, str | None]:
    """Read live circuit-breaker states and dropped/skipped trace counters from Redis."""
    registry = get_model_registry()
    default_breakers = [
        {"provider": m.provider, "model": m.id, "state": "unknown", "detail": "Redis unavailable"}
        for m in registry.models
    ]
    if redis_client is None:
        return default_breakers, 0, 0, "Redis client is not configured."

    try:
        async with asyncio.timeout(DASHBOARD_REDIS_TIMEOUT_S):
            raw_dropped = await redis_client.get(DROPPED_TRACES_KEY)
            raw_skipped = await redis_client.get(SKIPPED_TRACES_KEY)
            dropped = int(raw_dropped or 0)
            skipped = int(raw_skipped or 0)

            breakers: list[dict[str, Any]] = []
            has_hash = hasattr(redis_client, "hgetall")
            for m in registry.models:
                base = f"cb:live:{m.provider}:{m.id}"
                raw_state = await redis_client.hgetall(f"{base}:state") if has_hash else {}
                probe_val = await redis_client.get(f"{base}:probe")
                state_str = str((raw_state or {}).get("state") or "closed")
                open_until_ms = int((raw_state or {}).get("open_until_ms") or 0)
                open_count = int((raw_state or {}).get("open_count") or 0)

                if state_str == "open":
                    if open_until_ms > now_ms:
                        rem_s = max(1, math.ceil((open_until_ms - now_ms) / 1000.0))
                        live_state = "open"
                        detail = f"re-checks in {rem_s}s (trips: {open_count})"
                    else:
                        live_state = "half_open"
                        detail = "probe in flight" if probe_val else "awaiting probe"
                elif state_str == "half_open":
                    live_state = "half_open"
                    detail = "probe in flight" if probe_val else "awaiting probe"
                else:
                    live_state = "closed"
                    detail = "healthy"

                breakers.append(
                    {
                        "provider": m.provider,
                        "model": m.id,
                        "state": live_state,
                        "detail": detail,
                    }
                )
        return breakers, dropped, skipped, None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Dashboard Redis read failed (%s)", type(exc).__name__)
        return default_breakers, 0, 0, f"Redis is unavailable ({type(exc).__name__})."


def _parse_json_column(raw: Any, fallback: Any) -> Any:
    """Decode a JSONB value returned by asyncpg or a fake test DB."""
    if raw is None:
        return fallback
    if isinstance(raw, (dict, list)):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return fallback
    return fallback


def _parse_optional_int(raw: str | None) -> int | None:
    """Parse an optional query-string integer, ignoring text and numbers too big to store."""
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError:
        return None
    return value if abs(value) <= MAX_PG_INT32 else None


router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/login")
async def login_get(request: Request) -> Response:
    """Show the login page, or redirect to ``/admin`` if already signed in."""
    if _current_session(request) is not None:
        return RedirectResponse(url="/admin", status_code=303, headers=ADMIN_SECURITY_HEADERS)
    return _render_login_page(request)


@router.post("/login")
async def login_post(request: Request) -> Response:
    """Verify CSRF, enforce login rate limit, verify role password, and issue cookie."""
    cfg = request.app.state.settings
    form = await parse_urlencoded_form(request)
    role = form.get("role", "").strip().lower()
    password = form.get("password", "")
    csrf_token = form.get("csrf_token", "")

    if not enabled_login_roles(cfg):
        return _render_login_page(
            request,
            status_code=403,
            error_message="Dashboard login is disabled (SESSION_SECRET or passwords are not set).",
            selected_role=role,
        )

    if not verify_login_csrf(cfg, request, csrf_token):
        return _render_login_page(
            request,
            status_code=403,
            error_message="Invalid or expired form token. Please submit the login form again.",
            selected_role=role,
        )

    limiter = request.app.state.login_limiter
    allowed, retry_after_s = await limiter.check_allowed(role)
    if not allowed:
        return _render_login_page(
            request,
            status_code=429,
            error_message=f"Too many login attempts. Try again in {retry_after_s} seconds.",
            selected_role=role,
            extra_headers={"Retry-After": str(retry_after_s)},
        )

    if not verify_role_password(cfg, role, password):
        await limiter.record_failure(role)
        return _render_login_page(
            request,
            status_code=401,
            error_message="Invalid role or password.",
            selected_role=role,
        )

    now_s = int(request.app.state.clock_fn())
    cookie_val, _session = create_session_cookie_value(cfg, role=role, now_s=now_s)
    redirect = RedirectResponse(url="/admin", status_code=303, headers=ADMIN_SECURITY_HEADERS)
    set_session_cookie(redirect, cookie_val, secure=is_https_request(request))
    return redirect


@router.post("/logout")
async def logout_post(request: Request) -> Response:
    """Verify session and CSRF token, clear the session cookie, and return to login."""
    session = _current_session(request)
    if session is None:
        return RedirectResponse(url="/admin", status_code=303, headers=ADMIN_SECURITY_HEADERS)

    cfg = request.app.state.settings
    form = await parse_urlencoded_form(request)
    if not verify_session_csrf(cfg, session, form.get("csrf_token")):
        return _html_response(
            "<!doctype html><title>403 Forbidden</title><p>Invalid CSRF token.</p>",
            status_code=403,
        )

    redirect = RedirectResponse(url="/admin", status_code=303, headers=ADMIN_SECURITY_HEADERS)
    clear_session_cookie(redirect, secure=is_https_request(request))
    return redirect


@router.get("")
@router.get("/")
async def admin_dashboard(request: Request) -> Response:
    """Render the observability dashboard, or only the login page when logged out."""
    session = _current_session(request)
    if session is None:
        return _render_login_page(request)

    cfg = request.app.state.settings
    jinja_env: Environment = request.app.state.jinja_env
    now_epoch = float(request.app.state.clock_fn())
    now_utc = datetime.fromtimestamp(now_epoch, tz=timezone.utc)
    range_key, start_utc, end_utc = resolve_time_range(
        request.query_params.get("range"),
        now_utc=now_utc,
    )

    summary: dict[str, Any] = {
        "total_requests": 0,
        "ok_requests": 0,
        "rejected_4xx": 0,
        "disconnected_499": 0,
        "error_5xx": 0,
        "non_499_requests": 0,
        "total_spend_micro_inr": 0,
        "p50_latency_ms": None,
        "p95_latency_ms": None,
        "error_rate": 0.0,
        "cache_hits": 0,
        "cache_misses": 0,
        "cache_bypasses": 0,
        "cache_hit_rate": 0.0,
    }
    team_rows: list[dict[str, Any]] = []
    model_rows: list[dict[str, Any]] = []
    db_error: str | None = None

    db_pool = request.app.state.db_pool
    if db_pool is None:
        db_error = "Database connection pool is unavailable."
    else:
        try:
            async with db_connection(db_pool, DASHBOARD_DB_TIMEOUT_S) as conn:
                s_row = await conn.fetchrow(SUMMARY_SQL, start_utc, end_utc)
                t_rows = await conn.fetch(SPEND_BY_TEAM_SQL, start_utc, end_utc)
                m_rows = await conn.fetch(BY_MODEL_SQL, start_utc, end_utc)

            if s_row is not None:
                non_499 = int(s_row["non_499_requests"] or 0)
                err_5xx = int(s_row["error_5xx"] or 0)
                hits = int(s_row["cache_hits"] or 0)
                misses = int(s_row["cache_misses"] or 0)
                summary = {
                    "total_requests": int(s_row["total_requests"] or 0),
                    "ok_requests": int(s_row["ok_requests"] or 0),
                    "rejected_4xx": int(s_row["rejected_4xx"] or 0),
                    "disconnected_499": int(s_row["disconnected_499"] or 0),
                    "error_5xx": err_5xx,
                    "non_499_requests": non_499,
                    "total_spend_micro_inr": int(s_row["total_spend_micro_inr"] or 0),
                    "p50_latency_ms": s_row["p50_latency_ms"],
                    "p95_latency_ms": s_row["p95_latency_ms"],
                    "error_rate": (err_5xx / non_499) if non_499 > 0 else 0.0,
                    "cache_hits": hits,
                    "cache_misses": misses,
                    "cache_bypasses": int(s_row["cache_bypasses"] or 0),
                    "cache_hit_rate": (hits / (hits + misses)) if (hits + misses) > 0 else 0.0,
                }
            team_rows = [dict(r) for r in (t_rows or [])]
            model_rows = [dict(r) for r in (m_rows or [])]
        except TimeoutError:
            db_error = "Postgres timed out after 5 seconds."
        except Exception as exc:  # noqa: BLE001
            logger.warning("Dashboard Postgres query failed (%s)", type(exc).__name__)
            db_error = f"Postgres is unavailable ({type(exc).__name__})."

    breakers, dropped, skipped, redis_error = await _fetch_redis_telemetry(
        request.app.state.redis,
        now_ms=int(now_epoch * 1000),
    )

    template = jinja_env.get_template("dashboard.html")
    html = template.render(
        session=session,
        csrf_token=session_csrf_token(cfg, session),
        active_nav="dashboard",
        range_key=range_key,
        range_label=TIME_RANGES[range_key],
        time_ranges=TIME_RANGES,
        start_utc=start_utc,
        end_utc=end_utc,
        summary=summary,
        team_rows=team_rows,
        model_rows=model_rows,
        breakers=breakers,
        dropped_traces=dropped,
        skipped_traces=skipped,
        db_error=db_error,
        redis_error=redis_error,
    )
    return _html_response(html)


@router.get("/traces")
async def admin_traces_list(request: Request) -> Response:
    """Render newest-first paginated traces (50 per page) with optional filters."""
    session = _current_session(request)
    if session is None:
        return _render_login_page(request)

    cfg = request.app.state.settings
    jinja_env: Environment = request.app.state.jinja_env
    registry = get_model_registry()

    team_filter = _parse_optional_int(request.query_params.get("team_id"))
    status_filter = _parse_optional_int(request.query_params.get("status"))
    provider_raw = (request.query_params.get("provider") or "").strip()
    provider_filter = provider_raw if provider_raw else None
    group_raw = (request.query_params.get("trace_group") or "").strip()
    group_filter = group_raw[:64] if group_raw else None
    raw_page = _parse_optional_int(request.query_params.get("page"))
    page = max(1, raw_page if raw_page is not None else 1)
    offset = (page - 1) * TRACES_PAGE_SIZE

    traces: list[dict[str, Any]] = []
    teams: list[dict[str, Any]] = []
    has_next = False
    db_error: str | None = None

    db_pool = request.app.state.db_pool
    if db_pool is None:
        db_error = "Database connection pool is unavailable."
    else:
        try:
            async with db_connection(db_pool, DASHBOARD_DB_TIMEOUT_S) as conn:
                t_list = await conn.fetch(TEAMS_LIST_SQL)
                rows = await conn.fetch(
                    TRACES_LIST_SQL,
                    team_filter,
                    status_filter,
                    provider_filter,
                    group_filter,
                    offset,
                )
            teams = [dict(r) for r in (t_list or [])]
            all_rows = [dict(r) for r in (rows or [])]
            if len(all_rows) > TRACES_PAGE_SIZE:
                has_next = True
                traces = all_rows[:TRACES_PAGE_SIZE]
            else:
                traces = all_rows
        except TimeoutError:
            db_error = "Postgres timed out after 5 seconds."
        except Exception as exc:  # noqa: BLE001
            logger.warning("Traces list Postgres query failed (%s)", type(exc).__name__)
            db_error = f"Postgres is unavailable ({type(exc).__name__})."

    base_params: dict[str, str] = {}
    if team_filter is not None:
        base_params["team_id"] = str(team_filter)
    if status_filter is not None:
        base_params["status"] = str(status_filter)
    if provider_filter:
        base_params["provider"] = provider_filter
    if group_filter:
        base_params["trace_group"] = group_filter

    def _page_url(target_page: int) -> str:
        params = {**base_params, "page": str(target_page)}
        return f"/admin/traces?{urlencode(params)}"

    refresh_qs = urlencode({**base_params, "page": str(page)})
    template = jinja_env.get_template("traces.html")
    html = template.render(
        session=session,
        csrf_token=session_csrf_token(cfg, session),
        active_nav="traces",
        traces=traces,
        teams=teams,
        providers=sorted(registry.providers.keys()),
        filters={
            "team_id": team_filter,
            "status": status_filter,
            "provider": provider_filter or "",
            "trace_group": group_filter or "",
        },
        page=page,
        has_prev=page > 1,
        has_next=has_next,
        prev_url=_page_url(page - 1) if page > 1 else None,
        next_url=_page_url(page + 1) if has_next else None,
        refresh_url=f"/admin/traces?{refresh_qs}" if refresh_qs else "/admin/traces",
        db_error=db_error,
    )
    return _html_response(html)


@router.get("/traces/{trace_id}")
async def admin_trace_detail(request: Request, trace_id: str) -> Response:
    """Render every field of a single trace with strict HTML escaping and CSP."""
    session = _current_session(request)
    if session is None:
        return _render_login_page(request)

    cfg = request.app.state.settings
    jinja_env: Environment = request.app.state.jinja_env
    trace_row: dict[str, Any] | None = None
    db_error: str | None = None

    db_pool = request.app.state.db_pool
    if db_pool is None:
        db_error = "Database connection pool is unavailable."
    else:
        try:
            async with db_connection(db_pool, DASHBOARD_DB_TIMEOUT_S) as conn:
                row = await conn.fetchrow(TRACE_DETAIL_SQL, trace_id)
            if row is not None:
                trace_row = dict(row)
        except TimeoutError:
            db_error = "Postgres timed out after 5 seconds."
        except Exception as exc:  # noqa: BLE001
            logger.warning("Trace detail Postgres query failed (%s)", type(exc).__name__)
            db_error = f"Postgres is unavailable ({type(exc).__name__})."

    status_code = 200
    attempts: list[dict[str, Any]] = []
    pretty_request: str | None = None
    if trace_row is None and db_error is None:
        status_code = 404
    elif trace_row is not None:
        raw_attempts = _parse_json_column(trace_row.get("attempts"), [])
        attempts = raw_attempts if isinstance(raw_attempts, list) else []
        req_obj = _parse_json_column(trace_row.get("redacted_request"), None)
        if req_obj is not None:
            pretty_request = json.dumps(req_obj, indent=2, ensure_ascii=False, sort_keys=True)

    template = jinja_env.get_template("trace_detail.html")
    html = template.render(
        session=session,
        csrf_token=session_csrf_token(cfg, session),
        active_nav="traces",
        trace_id=trace_id,
        trace=trace_row,
        attempts=attempts,
        pretty_request=pretty_request,
        db_error=db_error,
    )
    return _html_response(html, status_code=status_code)
