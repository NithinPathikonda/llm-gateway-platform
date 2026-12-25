"""Unit tests for the read-only Streamable HTTP MCP server mounted at ``/mcp``.

Uses in-memory Postgres and Redis fakes only — no network, Docker, or AI model calls.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import statistics
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from pydantic import SecretStr

from control.app import create_control_app
from control.mcp_server import IST, resolve_ist_period
from gateway.app import create_app as create_gateway_app
from shared.config import Settings
from shared.security import hash_api_key

ADMIN_TOKEN = "mcp_admin_secret_test_token_99"
TEAM_A_KEY = "tom_team_alpha_secret_key_111"
TEAM_B_KEY = "tom_team_beta_secret_key_222"
REVOKED_KEY = "tom_team_revoked_secret_key_333"
SECRET_PROMPT = "SUPER_SECRET_USER_PROMPT_SHOULD_NEVER_LEAK"
SECRET_ANSWER = "SUPER_SECRET_MODEL_ANSWER_SHOULD_NEVER_LEAK"


class FakeMCPDB:
    """In-memory asyncpg-compatible fake enforcing ``readonly=True`` transactions."""

    def __init__(self, *, fail_all: bool = False, query_delay_s: float = 0.0) -> None:
        self.fail_all = fail_all
        self.query_delay_s = query_delay_s
        self.readonly_tx_count = 0
        self.team_name_lookups: list[str] = []
        self.teams: dict[int, dict[str, Any]] = {
            1: {"id": 1, "name": "team-alpha"},
            2: {"id": 2, "name": "team-beta"},
            3: {"id": 3, "name": "team-gamma"},
        }
        self.api_keys: dict[str, dict[str, Any]] = {
            hash_api_key(TEAM_A_KEY): {
                "team_id": 1,
                "team_name": "team-alpha",
                "prefix": TEAM_A_KEY[:12],
                "revoked_at": None,
            },
            hash_api_key(TEAM_B_KEY): {
                "team_id": 2,
                "team_name": "team-beta",
                "prefix": TEAM_B_KEY[:12],
                "revoked_at": None,
            },
            hash_api_key(REVOKED_KEY): {
                "team_id": 1,
                "team_name": "team-alpha",
                "prefix": REVOKED_KEY[:12],
                "revoked_at": datetime(2026, 12, 20, 0, 0, tzinfo=timezone.utc),
            },
        }
        self.traces: list[dict[str, Any]] = []

    @contextlib.asynccontextmanager
    async def acquire(self) -> AsyncIterator[FakeMCPConn]:
        if self.fail_all:
            raise OSError("Postgres connection refused")
        yield FakeMCPConn(self)


class FakeMCPConn:
    """Single fake connection implementing the fixed read-only MCP SQL queries."""

    def __init__(self, db: FakeMCPDB) -> None:
        self._db = db

    @contextlib.asynccontextmanager
    async def transaction(self, *, readonly: bool = False) -> AsyncIterator[None]:
        assert readonly is True, "All MCP queries must run inside a READ ONLY transaction"
        self._db.readonly_tx_count += 1
        yield

    def _filtered_traces(
        self, start_utc: datetime, end_utc: datetime, team_id: int | None
    ) -> list[dict[str, Any]]:
        out = []
        for tr in self._db.traces:
            if not (start_utc <= tr["ts"] < end_utc):
                continue
            if team_id is not None and tr["team_id"] != team_id:
                continue
            out.append(tr)
        return out

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if self._db.query_delay_s > 0:
            await asyncio.sleep(self._db.query_delay_s)
        sql = " ".join(query.split())

        if "FROM api_keys k" in sql:
            row = self._db.api_keys.get(str(args[0]))
            return dict(row) if row is not None else None

        if "FROM teams WHERE name = $1" in sql:
            name = str(args[0])
            self._db.team_name_lookups.append(name)
            for team in self._db.teams.values():
                if team["name"] == name:
                    return dict(team)
            return None

        if "percentile_cont(0.50)" in sql:
            rows = self._filtered_traces(args[0], args[1], args[2])
            ok_lat = sorted(float(r["latency_ms"]) for r in rows if 200 <= r["status"] < 300)
            p50 = _percentile(ok_lat, 0.50)
            p95 = _percentile(ok_lat, 0.95)
            return {
                "total_requests": len(rows),
                "ok_requests": sum(1 for r in rows if 200 <= r["status"] < 300),
                "rejected_4xx": sum(
                    1 for r in rows if 400 <= r["status"] < 500 and r["status"] != 499
                ),
                "disconnected_499": sum(1 for r in rows if r["status"] == 499),
                "error_5xx": sum(1 for r in rows if r["status"] >= 500),
                "non_499_requests": sum(1 for r in rows if r["status"] != 499),
                "input_tokens": sum(int(r["input_tokens"]) for r in rows),
                "output_tokens": sum(int(r["output_tokens"]) for r in rows),
                "total_spend_micro_inr": sum(int(r["cost_micro_inr"]) for r in rows),
                "p50_latency_ms": p50,
                "p95_latency_ms": p95,
                "cache_hits": sum(1 for r in rows if r["cache_status"] == "HIT"),
                "cache_misses": sum(1 for r in rows if r["cache_status"] == "MISS"),
                "cache_bypasses": sum(1 for r in rows if r["cache_status"] == "BYPASS"),
            }

        raise AssertionError(f"Unexpected fetchrow SQL: {sql}")

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        if self._db.query_delay_s > 0:
            await asyncio.sleep(self._db.query_delay_s)
        sql = " ".join(query.split())

        if "GROUP BY tr.team_id, t.name" in sql:
            rows = self._filtered_traces(args[0], args[1], args[2])
            limit = int(args[3])
            grouped: dict[int | None, dict[str, Any]] = {}
            for r in rows:
                tid = r["team_id"]
                tname = (
                    self._db.teams[tid]["name"]
                    if tid in self._db.teams
                    else "(deleted team)"
                )
                acc = grouped.setdefault(
                    tid,
                    {
                        "team_id": tid,
                        "team_name": tname,
                        "requests": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "spend_micro_inr": 0,
                    },
                )
                acc["requests"] += 1
                acc["input_tokens"] += int(r["input_tokens"])
                acc["output_tokens"] += int(r["output_tokens"])
                acc["spend_micro_inr"] += int(r["cost_micro_inr"])
            ordered = sorted(
                grouped.values(),
                key=lambda x: (-x["spend_micro_inr"], -x["requests"], x["team_name"]),
            )
            return ordered[:limit]

        if "GROUP BY COALESCE(provider, '(none)')" in sql:
            rows = [
                r
                for r in self._filtered_traces(args[0], args[1], args[2])
                if r["provider"] is not None or r["model"] is not None
            ]
            grouped_m: dict[tuple[str, str], dict[str, Any]] = {}
            for r in rows:
                key = (r["provider"] or "(none)", r["model"] or "(none)")
                acc = grouped_m.setdefault(
                    key,
                    {
                        "provider": key[0],
                        "model": key[1],
                        "requests": 0,
                        "ok_requests": 0,
                        "error_5xx": 0,
                        "non_499_requests": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "spend_micro_inr": 0,
                    },
                )
                acc["requests"] += 1
                if 200 <= r["status"] < 300:
                    acc["ok_requests"] += 1
                if r["status"] >= 500:
                    acc["error_5xx"] += 1
                if r["status"] != 499:
                    acc["non_499_requests"] += 1
                acc["input_tokens"] += int(r["input_tokens"])
                acc["output_tokens"] += int(r["output_tokens"])
                acc["spend_micro_inr"] += int(r["cost_micro_inr"])
            return sorted(
                grouped_m.values(),
                key=lambda x: (-x["requests"], -x["spend_micro_inr"], x["provider"], x["model"]),
            )

        raise AssertionError(f"Unexpected fetch SQL: {sql}")


def _percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


class FakeRedis:
    """In-memory Redis fake tracking stored keys so tests can verify only hashes are stored."""

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.counts: dict[str, int] = {}

    async def incr(self, key: str) -> int:
        if self.fail:
            raise ConnectionError("Redis is down")
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]

    async def expire(self, key: str, seconds: int) -> bool:
        if self.fail:
            raise ConnectionError("Redis is down")
        return True


def _make_trace(
    *,
    team_id: int,
    ts_ist: datetime,
    cost_micro_inr: int,
    status: int = 200,
    provider: str | None = "gemini",
    model: str | None = "gemini-3.5-flash-lite",
    input_tokens: int = 100,
    output_tokens: int = 50,
    latency_ms: int = 250,
    cache_status: str = "MISS",
) -> dict[str, Any]:
    return {
        "team_id": team_id,
        "ts": ts_ist.astimezone(timezone.utc),
        "status": status,
        "provider": provider,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_micro_inr": cost_micro_inr,
        "latency_ms": latency_ms,
        "cache_status": cache_status,
        "redacted_request": {"messages": [{"role": "user", "content": SECRET_PROMPT}]},
        "redacted_response": SECRET_ANSWER,
    }


def _mcp_headers(
    token: str | None,
    *,
    protocol_version: str = "2026-07-28",
    method: str = "tools/call",
    tool_name: str | None = None,
    origin: str | None = None,
) -> dict[str, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": protocol_version,
    }
    if protocol_version == "2026-07-28" and method:
        headers["MCP-Method"] = method
        if tool_name:
            headers["MCP-Name"] = tool_name
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    if origin is not None:
        headers["Origin"] = origin
    return headers


def _call_tool_body(
    name: str,
    arguments: dict[str, Any],
    req_id: int = 1,
    *,
    protocol_version: str = "2026-07-28",
) -> dict[str, Any]:
    params: dict[str, Any] = {"name": name, "arguments": arguments}
    if protocol_version == "2026-07-28":
        params["_meta"] = {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
        }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": params,
    }


@pytest.mark.asyncio
async def test_mcp_admin_team_isolation_concurrency_and_protocols() -> None:
    """Admin sees all teams, team keys see only themselves, concurrent callers stay separate."""
    now_ist = datetime(2026, 12, 25, 14, 0, 0, tzinfo=IST)
    db = FakeMCPDB(query_delay_s=0.01)
    db.traces.extend(
        [
            _make_trace(
                team_id=1,
                ts_ist=datetime(2026, 12, 24, 10, 0, tzinfo=IST),
                cost_micro_inr=12_345_678,
                latency_ms=200,
                cache_status="HIT",
            ),
            _make_trace(
                team_id=2,
                ts_ist=datetime(2026, 12, 24, 15, 0, tzinfo=IST),
                cost_micro_inr=25_000_000,
                latency_ms=400,
                provider="groq",
                model="openai/gpt-oss-20b",
                status=503,
                cache_status="MISS",
            ),
            _make_trace(
                team_id=2,
                ts_ist=datetime(2026, 12, 24, 16, 0, tzinfo=IST),
                cost_micro_inr=0,
                latency_ms=100,
                status=499,
                cache_status="BYPASS",
            ),
        ]
    )
    redis = FakeRedis()
    settings = Settings(
        control_url="http://control.test",
        mcp_admin_token=SecretStr(ADMIN_TOKEN),
    )
    control_app = create_control_app(
        settings=settings,
        db_pool=db,
        redis_client=redis,
        clock_fn=lambda: now_ist.timestamp(),
    )
    proxy_http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=control_app),
        follow_redirects=False,
    )
    gateway_app = create_gateway_app(
        settings=Settings(control_url="http://control.test"),
        db_pool=db,
        redis_client=redis,
        control_http_client=proxy_http,
    )

    async with (
        control_app.router.lifespan_context(control_app),
        gateway_app.router.lifespan_context(gateway_app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway_app), base_url="http://public.test"
        ) as client,
    ):
        # 1. Verify tools/list works on both 2026-07-28 and 2025-11-25 and marks all 3 read-only.
        list_2026 = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, protocol_version="2026-07-28", method="tools/list"),
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/list",
                "params": {
                    "_meta": {
                        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                        "io.modelcontextprotocol/clientCapabilities": {},
                    }
                },
            },
        )
        assert list_2026.status_code == 200
        tools = list_2026.json()["result"]["tools"]
        assert [t["name"] for t in tools] == [
            "get_spend_by_team",
            "get_usage_summary",
            "get_model_usage",
        ]
        assert all(t["annotations"]["readOnlyHint"] is True for t in tools)

        # 2025-11-25 initialize handshake + tools/call through the gateway proxy.
        init_2025 = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, protocol_version="2025-11-25"),
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "legacy-test", "version": "1.0"},
                },
            },
        )
        assert init_2025.status_code == 200
        assert init_2025.json()["result"]["protocolVersion"] == "2025-11-25"

        # 2. Concurrent callers: Admin + Team A + Team B at the exact same moment!
        r_admin, r_a, r_b = await asyncio.gather(
            client.post(
                "/mcp",
                headers=_mcp_headers(ADMIN_TOKEN, protocol_version="2026-07-28", tool_name="get_spend_by_team"),
                json=_call_tool_body("get_spend_by_team", {"period": "yesterday"}),
            ),
            client.post(
                "/mcp",
                headers=_mcp_headers(TEAM_A_KEY, protocol_version="2025-11-25"),
                json=_call_tool_body(
                    "get_spend_by_team",
                    {"period": "yesterday"},
                    protocol_version="2025-11-25",
                ),
            ),
            client.post(
                "/mcp",
                headers=_mcp_headers(TEAM_B_KEY, protocol_version="2026-07-28", tool_name="get_spend_by_team"),
                json=_call_tool_body("get_spend_by_team", {"period": "yesterday"}),
            ),
        )
        for resp in (r_admin, r_a, r_b):
            assert resp.status_code == 200
            result = resp.json()["result"]
            assert result["isError"] is False
            # Structured content and text JSON must match and never leak secrets/prompts.
            structured = result["structuredContent"]
            text_json = json.loads(result["content"][0]["text"])
            assert text_json == structured
            raw_dump = resp.text
            for secret in (
                ADMIN_TOKEN,
                TEAM_A_KEY,
                TEAM_B_KEY,
                TEAM_A_KEY[:12],
                hash_api_key(TEAM_A_KEY),
                SECRET_PROMPT,
                SECRET_ANSWER,
            ):
                assert secret not in raw_dump

        admin_data = r_admin.json()["result"]["structuredContent"]
        assert [t["team_name"] for t in admin_data["teams"]] == ["team-beta", "team-alpha"]
        assert admin_data["teams"][0]["spend_inr"] == "25.000000"
        assert admin_data["teams"][1]["spend_inr"] == "12.345678"

        a_data = r_a.json()["result"]["structuredContent"]
        b_data = r_b.json()["result"]["structuredContent"]
        assert [t["team_name"] for t in a_data["teams"]] == ["team-alpha"]
        assert [t["team_name"] for t in b_data["teams"]] == ["team-beta"]

        # 3. Team A naming another team (existing or nonexistent) gets identical error, no DB lookup.
        db.team_name_lookups.clear()
        err_existing = await client.post(
            "/mcp",
            headers=_mcp_headers(TEAM_A_KEY, tool_name="get_usage_summary"),
            json=_call_tool_body("get_usage_summary", {"period": "yesterday", "team": "team-beta"}),
        )
        err_missing = await client.post(
            "/mcp",
            headers=_mcp_headers(TEAM_A_KEY, tool_name="get_usage_summary"),
            json=_call_tool_body(
                "get_usage_summary", {"period": "yesterday", "team": "does-not-exist"}
            ),
        )
        assert err_existing.json()["result"]["isError"] is True
        assert err_missing.json()["result"]["isError"] is True
        assert (
            err_existing.json()["result"]["content"][0]["text"]
            == err_missing.json()["result"]["content"][0]["text"]
        )
        assert db.team_name_lookups == []

        # 4. get_usage_summary & get_model_usage match dashboard rules (499 excluded from error_rate).
        summary_resp = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_usage_summary"),
            json=_call_tool_body("get_usage_summary", {"period": "yesterday"}),
        )
        s = summary_resp.json()["result"]["structuredContent"]
        assert s["requests"] == 3
        assert s["error_5xx"] == 1
        assert s["disconnected_499"] == 1
        assert s["error_rate"] == 0.5  # 1 / (3 - 1)
        assert s["cache_hits"] == 1 and s["cache_misses"] == 1 and s["cache_hit_rate"] == 0.5
        assert s["spend_inr"] == "37.345678"

        model_resp = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_model_usage"),
            json=_call_tool_body("get_model_usage", {"period": "yesterday"}),
        )
        models = model_resp.json()["result"]["structuredContent"]["models"]
        assert len(models) == 2

        # 5. Redis stores ONLY token hashes, never raw tokens.
        for key in redis.counts:
            assert ADMIN_TOKEN not in key
            assert TEAM_A_KEY not in key
            assert TEAM_B_KEY not in key

        # 6. Foreign Origin header is rejected with 403; absent Origin worked above.
        foreign = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_spend_by_team", origin="https://evil.example"),
            json=_call_tool_body("get_spend_by_team", {"period": "yesterday"}),
        )
        assert foreign.status_code == 403

    await proxy_http.aclose()


@pytest.mark.asyncio
async def test_mcp_auth_errors_blank_admin_and_db_down_503() -> None:
    """Missing, wrong, revoked, non-ASCII tokens and blank admin return 401; DB down returns 503."""
    db = FakeMCPDB()
    redis = FakeRedis()
    app_no_admin = create_control_app(
        settings=Settings(control_url="http://control.test", mcp_admin_token=None),
        db_pool=db,
        redis_client=redis,
    )
    async with (
        app_no_admin.router.lifespan_context(app_no_admin),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_no_admin), base_url="http://control.test"
        ) as client,
    ):
        for token in (None, "", "wrong-token", REVOKED_KEY, ADMIN_TOKEN):
            resp = await client.post(
                "/mcp",
                headers=_mcp_headers(token),
                json=_call_tool_body("get_spend_by_team", {"period": "today"}),
            )
            assert resp.status_code == 401
            assert resp.json()["error"]["code"] == "invalid_api_key"

        # Non-ASCII Bearer token sent via latin-1 encoded header must return 401, not 500.
        non_ascii_headers = [
            (b"content-type", b"application/json"),
            (b"accept", b"application/json"),
            (b"mcp-protocol-version", b"2026-07-28"),
            (b"authorization", "Bearer café-token".encode("latin-1")),
        ]
        resp_na = await client.post(
            "/mcp",
            headers=non_ascii_headers,
            json=_call_tool_body("get_spend_by_team", {"period": "today"}),
        )
        assert resp_na.status_code == 401
        assert resp_na.json()["error"]["code"] == "invalid_api_key"

    # Database down -> 503 service_unavailable (NOT 401).
    down_db = FakeMCPDB(fail_all=True)
    app_down = create_control_app(
        settings=Settings(control_url="http://control.test", mcp_admin_token=SecretStr(ADMIN_TOKEN)),
        db_pool=down_db,
        redis_client=redis,
    )
    async with (
        app_down.router.lifespan_context(app_down),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_down), base_url="http://control.test"
        ) as client,
    ):
        r_503 = await client.post(
            "/mcp",
            headers=_mcp_headers(TEAM_A_KEY),
            json=_call_tool_body("get_spend_by_team", {"period": "today"}),
        )
        assert r_503.status_code == 503
        assert r_503.json()["error"]["code"] == "service_unavailable"

        # Admin token succeeds auth, then tool returns a clean DB-down tool error.
        r_admin_down = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_spend_by_team"),
            json=_call_tool_body("get_spend_by_team", {"period": "today"}),
        )
        assert r_admin_down.status_code == 200
        assert r_admin_down.json()["result"]["isError"] is True


@pytest.mark.asyncio
async def test_mcp_ist_boundaries_ties_empty_validation_and_redis_down() -> None:
    """Cover IST 23:59:59/00:00:00 edges, 1st of month, ties, empty data, bad args, Redis down."""
    # First day of month in IST (2026-12-01 00:05:00 IST): yesterday is Nov 30, this_month is Dec 1..Jan 1.
    first_of_month_utc = datetime(2026, 12, 1, 0, 5, 0, tzinfo=IST).astimezone(timezone.utc)
    _, _, y_start, y_end = resolve_ist_period("yesterday", now_utc=first_of_month_utc)
    assert y_start == datetime(2026, 11, 30, 0, 0, 0, tzinfo=IST)
    assert y_end == datetime(2026, 12, 1, 0, 0, 0, tzinfo=IST)

    _, _, m_start, m_end = resolve_ist_period("this_month", now_utc=first_of_month_utc)
    assert m_start == datetime(2026, 12, 1, 0, 0, 0, tzinfo=IST)
    assert m_end == datetime(2027, 1, 1, 0, 0, 0, tzinfo=IST)

    now_ist = datetime(2026, 12, 25, 9, 0, 0, tzinfo=IST)
    db = FakeMCPDB()
    # Exact tie at 5.000000 INR on Dec 24 (23:59:59 IST included in yesterday!), plus Dec 25 00:00:00 IST in today!
    db.traces.extend(
        [
            _make_trace(
                team_id=1,
                ts_ist=datetime(2026, 12, 24, 23, 59, 59, tzinfo=IST),
                cost_micro_inr=5_000_000,
            ),
            _make_trace(
                team_id=2,
                ts_ist=datetime(2026, 12, 24, 0, 0, 0, tzinfo=IST),
                cost_micro_inr=5_000_000,
            ),
            _make_trace(
                team_id=3,
                ts_ist=datetime(2026, 12, 24, 12, 0, 0, tzinfo=IST),
                cost_micro_inr=1_000_000,
            ),
            _make_trace(
                team_id=3,
                ts_ist=datetime(2026, 12, 25, 0, 0, 0, tzinfo=IST),
                cost_micro_inr=99_000_000,
            ),
        ]
    )
    down_redis = FakeRedis(fail=True)
    app = create_control_app(
        settings=Settings(control_url="http://control.test", mcp_admin_token=SecretStr(ADMIN_TOKEN)),
        db_pool=db,
        redis_client=down_redis,
        clock_fn=lambda: now_ist.timestamp(),
    )
    app.state.mcp_runtime.rate_limiter.fallback_rpm_limit = 6

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://control.test"
        ) as client,
    ):
        # 1. Ties on yesterday (23:59:59 included, Dec 25 00:00:00 excluded!).
        r_tie = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_spend_by_team"),
            json=_call_tool_body("get_spend_by_team", {"period": "yesterday"}),
        )
        tie_data = r_tie.json()["result"]["structuredContent"]
        assert tie_data["has_top_tie"] is True
        assert tie_data["top_teams"] == ["team-alpha", "team-beta"]
        assert [(t["team_name"], t["rank"], t["tied"], t["spend_inr"]) for t in tie_data["teams"]] == [
            ("team-alpha", 1, True, "5.000000"),
            ("team-beta", 1, True, "5.000000"),
            ("team-gamma", 3, False, "1.000000"),
        ]

        # 2. Today includes 2026-12-25 00:00:00 IST (team-gamma only).
        r_today = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_spend_by_team"),
            json=_call_tool_body("get_spend_by_team", {"period": "today"}),
        )
        today_data = r_today.json()["result"]["structuredContent"]
        assert [t["team_name"] for t in today_data["teams"]] == ["team-gamma"]

        # 3. Empty data (team-alpha has no traces today) -> normal empty result, not error.
        r_empty = await client.post(
            "/mcp",
            headers=_mcp_headers(TEAM_A_KEY, tool_name="get_spend_by_team"),
            json=_call_tool_body("get_spend_by_team", {"period": "today"}),
        )
        assert r_empty.json()["result"]["isError"] is False
        assert r_empty.json()["result"]["structuredContent"]["teams"] == []

        # 4. Bad period & bad limit -> tool errors.
        r_bad_p = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_spend_by_team"),
            json=_call_tool_body("get_spend_by_team", {"period": "last_year"}),
        )
        assert r_bad_p.json()["result"]["isError"] is True

        r_bad_lim = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_spend_by_team"),
            json=_call_tool_body("get_spend_by_team", {"period": "today", "limit": 51}),
        )
        assert r_bad_lim.json()["result"]["isError"] is True

        # 5. Redis down uses the small in-memory fallback limit (6 per token).
        for _ in range(2):
            ok_more = await client.post(
                "/mcp",
                headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_model_usage"),
                json=_call_tool_body("get_model_usage", {"period": "today"}),
            )
            assert ok_more.status_code == 200
        limited = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_model_usage"),
            json=_call_tool_body("get_model_usage", {"period": "today"}),
        )
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "rate_limit_exceeded"
        assert int(limited.headers["retry-after"]) >= 1


@pytest.mark.asyncio
async def test_tie_for_first_place_is_reported_even_when_only_one_team_is_asked_for() -> None:
    now = datetime(2026, 12, 25, 6, 0, tzinfo=timezone.utc)
    db = FakeMCPDB()
    db.traces = [
        _make_trace(
            team_id=team_id,
            ts_ist=datetime(2026, 12, 24, 12, 0, tzinfo=IST),
            cost_micro_inr=5_000_000,
        )
        for team_id in (1, 2)
    ]
    app = create_control_app(
        Settings(control_url="http://control.test", mcp_admin_token=SecretStr(ADMIN_TOKEN)),
        db_pool=db,
        redis_client=FakeRedis(),
        clock_fn=now.timestamp,
    )
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://control.test") as client,
    ):
        response = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_spend_by_team"),
            json=_call_tool_body("get_spend_by_team", {"period": "yesterday", "limit": 1}),
        )
        deep = await client.post(
            "/mcp",
            headers=_mcp_headers(ADMIN_TOKEN, tool_name="get_spend_by_team"),
            content="[" * 200_000,
        )
    result = response.json()["result"]["structuredContent"]
    assert len(result["teams"]) == 1
    assert result["teams"][0]["tied"] is True
    assert result["has_top_tie"] is True
    assert result["top_teams"] == ["team-alpha", "team-beta"]
    assert deep.status_code == 400
