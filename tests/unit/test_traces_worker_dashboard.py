"""Unit tests for proxy cookie isolation, request tracing, worker persistence, and admin UI.

Uses in-memory fakes only (FakeRedis, FakeTraceDB, MockProviderAdapter) with zero network,
Postgres, or real provider quota usage.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import asyncpg
import fakeredis.aioredis as fakeredis_aio
import httpx
import pytest

from control.app import create_control_app
from control.auth import (
    SESSION_COOKIE_NAME,
    create_session_cookie_value,
    verify_session_cookie_value,
    verify_session_csrf,
)
from control.dashboard import _parse_optional_int
from gateway.app import create_app
from gateway.auth import AuthContext
from gateway.budget import BudgetManager, ist_month_info
from gateway.cache import SemanticCache
from gateway.limits import RateLimiter
from gateway.providers.base import CompletionResult, ProviderAdapter, ProviderError, StreamChunk, Usage
from gateway.providers.mock import MockProviderAdapter
from gateway.traces import (
    DROPPED_TRACES_KEY,
    TRACE_STREAM_KEY,
    TraceExporter,
    TraceRecorder,
    clean_pg_text,
    sanitize_trace_group,
    sanitize_trace_request,
    sanitize_trace_response,
)
from shared.config import Settings
from shared.models import ModelConfig
from shared.security import hash_api_key
from worker.main import create_pool_with_retries
from worker.traces import SKIPPED_TRACES_KEY, TRACE_GROUP_NAME, TraceWorker

TEST_KEY = "tom_trace_test_key_1"


async def _no_sleep(_s: float) -> None:
    return None


def _extract_csrf(html: str) -> str:
    match = re.search(r'name="csrf_token"\s+value="([^"]*)"', html)
    assert match is not None, "csrf_token hidden input not found"
    return match.group(1)


class FakeAuthAndTraceDB:
    """In-memory fake Postgres supporting gateway auth, worker trace inserts, and admin queries."""

    def __init__(
        self,
        *,
        rpm: int = 60,
        budget_micro_inr: int = 50_000_000,
        blocked_topics: list[str] | None = None,
        cache_enabled: bool = True,
    ) -> None:
        self.key_row = {
            "key_id": 10,
            "team_id": 1,
            "rpm": rpm,
            "revoked_at": None,
            "team_name": "alpha-team",
            "budget_micro_inr": budget_micro_inr,
            "token_budget": None,
            "blocked_topics": blocked_topics or [],
            "cache_enabled": cache_enabled,
            "cache_threshold": 0.90,
            "cache_ttl_s": 3600,
            "default_route_id": 1,
            "routes": [{"id": 1, "name": "default", "policy": "cheapest", "allowed_models": None}],
        }
        self._by_hash = {hash_api_key(TEST_KEY): self.key_row}
        self.teams: dict[int, str] = {1: "alpha-team"}
        self.keys: set[int] = {10}
        self.traces: dict[str, dict[str, Any]] = {}
        self.down: bool = False
        self.commit_count: int = 0
        self.acquire_count: int = 0
        self.on_commit_callback: Any = None
        self.reject_trace_ids: set[str] = set()

    @asynccontextmanager
    async def acquire(self):
        self.acquire_count += 1
        if self.down:
            raise ConnectionError("fake postgres down")
        db = self
        staged: list[tuple[Any, ...]] = []

        class _Conn:
            @asynccontextmanager
            async def transaction(self):
                if db.down:
                    raise ConnectionError("fake postgres down")
                staged.clear()
                yield
                if db.down:
                    raise ConnectionError("fake postgres lost before commit")
                for row in staged:
                    db._apply_insert(row)
                db.commit_count += 1
                if db.on_commit_callback is not None:
                    db.on_commit_callback()

            async def executemany(self, sql: str, rows: list[tuple[Any, ...]]) -> None:
                if "INSERT INTO traces" in sql:
                    for r in rows:
                        db._validate_row(r)
                    staged.extend(rows)

            async def execute(self, sql: str, *args: Any) -> str:
                if "INSERT INTO traces" in sql:
                    db._validate_row(args)
                    staged.append(args)
                return "INSERT 0 1"

            async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
                if "FROM api_keys k" in query:
                    return db._by_hash.get(args[0])
                if "percentile_cont(0.50)" in query:
                    start_utc, end_utc = args
                    in_win = [
                        t for t in db.traces.values() if start_utc <= t["ts"] <= end_utc
                    ]
                    ok = [t for t in in_win if 200 <= t["status"] < 300]
                    lats = sorted(t["latency_ms"] for t in ok)
                    p50 = float(lats[len(lats) // 2]) if lats else None
                    p95 = float(lats[int(len(lats) * 0.95)]) if lats else None
                    return {
                        "total_requests": len(in_win),
                        "ok_requests": len(ok),
                        "rejected_4xx": sum(
                            1 for t in in_win if 400 <= t["status"] < 500 and t["status"] != 499
                        ),
                        "disconnected_499": sum(1 for t in in_win if t["status"] == 499),
                        "error_5xx": sum(1 for t in in_win if t["status"] >= 500),
                        "non_499_requests": sum(1 for t in in_win if t["status"] != 499),
                        "total_spend_micro_inr": sum(t["cost_micro_inr"] for t in in_win),
                        "p50_latency_ms": p50,
                        "p95_latency_ms": p95,
                        "cache_hits": sum(1 for t in in_win if t["cache_status"] == "HIT"),
                        "cache_misses": sum(1 for t in in_win if t["cache_status"] == "MISS"),
                        "cache_bypasses": sum(1 for t in in_win if t["cache_status"] == "BYPASS"),
                    }
                if "COALESCE(SUM(cost_micro_inr)" in query:
                    return {"total_inr": 0, "total_tok": 0}
                if "WHERE tr.id = $1" in query:
                    tr = db.traces.get(args[0])
                    if tr is None:
                        return None
                    return {
                        **tr,
                        "team_name": db.teams.get(tr["team_id"], "(deleted)"),
                    }
                return None

            async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
                if "FROM cache_entries" in query:
                    return []
                if "SELECT id, name FROM teams" in query:
                    return [{"id": tid, "name": name} for tid, name in sorted(db.teams.items())]
                if "GROUP BY tr.team_id" in query:
                    start_utc, end_utc = args
                    in_win = [
                        t for t in db.traces.values() if start_utc <= t["ts"] <= end_utc
                    ]
                    if not in_win:
                        return []
                    return [
                        {
                            "team_id": 1,
                            "team_name": db.teams.get(1, "(deleted team)"),
                            "requests": len(in_win),
                            "input_tokens": sum(t["input_tokens"] for t in in_win),
                            "output_tokens": sum(t["output_tokens"] for t in in_win),
                            "spend_micro_inr": sum(t["cost_micro_inr"] for t in in_win),
                        }
                    ]
                if "GROUP BY COALESCE(provider" in query:
                    return []
                if "FROM traces tr" in query and "LIMIT 51" in query:
                    team_f, status_f, prov_f, grp_f, offset = args
                    items = sorted(
                        db.traces.values(),
                        key=lambda x: (x["ts"], x["id"]),
                        reverse=True,
                    )
                    filtered = [
                        {**t, "team_name": db.teams.get(t["team_id"], "(deleted)")}
                        for t in items
                        if (team_f is None or t["team_id"] == team_f)
                        and (status_f is None or t["status"] == status_f)
                        and (prov_f is None or t["provider"] == prov_f)
                        and (grp_f is None or t["trace_group"] == grp_f)
                    ]
                    return filtered[offset : offset + 51]
                return []

        yield _Conn()

    def _validate_row(self, row: tuple[Any, ...]) -> None:
        trace_id, team_id, key_id = row[0], row[1], row[2]
        if trace_id in self.reject_trace_ids:
            raise asyncpg.DataError("simulated unrecoverable data error")
        if team_id is not None and team_id not in self.teams:
            raise asyncpg.ForeignKeyViolationError("fk_traces_team")
        if key_id is not None and key_id not in self.keys:
            raise asyncpg.ForeignKeyViolationError("fk_traces_key")

    def _apply_insert(self, row: tuple[Any, ...]) -> None:
        trace_id = row[0]
        if trace_id in self.traces:
            return  # ON CONFLICT (id) DO NOTHING
        self.traces[trace_id] = {
            "id": row[0],
            "team_id": row[1],
            "key_id": row[2],
            "trace_group": row[3],
            "ts": row[4],
            "route": row[5],
            "policy": row[6],
            "requested_model": row[7],
            "provider": row[8],
            "model": row[9],
            "prompt_name": row[10],
            "prompt_version": row[11],
            "status": row[12],
            "error_code": row[13],
            "input_tokens": row[14],
            "output_tokens": row[15],
            "usage_estimated": row[16],
            "cost_micro_inr": row[17],
            "latency_ms": row[18],
            "ttft_ms": row[19],
            "overhead_ms": row[20],
            "cache_status": row[21],
            "fallback": row[22],
            "attempts": row[23],
            "redacted_request": row[24],
            "redacted_response": row[25],
        }


async def _read_stream_traces(redis: Any) -> list[dict[str, Any]]:
    entries = await redis.xrange(TRACE_STREAM_KEY, "-", "+")
    return [json.loads(fields["payload"]) for _eid, fields in entries]


# --- 1. Cookie leak between visitors through gateway proxy ---


@pytest.mark.asyncio
async def test_proxy_never_leaks_login_cookies_between_visitors() -> None:
    cfg = Settings(
        admin_password="correct-admin-password",
        judge_password="correct-judge-password",
        session_secret="super-secret-signing-key-32-bytes",
        control_url="http://control.internal:8001",
    )
    db = FakeAuthAndTraceDB()
    redis = fakeredis_aio.FakeRedis(decode_responses=True)

    control_app = create_control_app(settings=cfg, db_pool=db, redis_client=redis)
    ctrl_proxy_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=control_app),
        base_url="http://control.internal:8001",
    )
    gateway_app = create_app(
        settings=cfg,
        db_pool=db,
        redis_client=redis,
        control_http_client=ctrl_proxy_client,
        providers={"gemini": MockProviderAdapter(provider_name="gemini", reply_text="ok")},
    )

    async with control_app.router.lifespan_context(control_app):
        async with gateway_app.router.lifespan_context(gateway_app):
            # Visitor A logs in through the gateway proxy
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway_app),
                base_url="http://gateway.public",
            ) as visitor_a:
                login_page = await visitor_a.get("/admin")
                assert "Sign in" in login_page.text
                csrf = _extract_csrf(login_page.text)

                res_login = await visitor_a.post(
                    "/admin/login",
                    data={"role": "admin", "password": "correct-admin-password", "csrf_token": csrf},
                )
                assert res_login.status_code == 303
                assert SESSION_COOKIE_NAME in res_login.cookies

                dash_a = await visitor_a.get("/admin")
                assert dash_a.status_code == 200
                assert "Observability Dashboard" in dash_a.text

                # Proxy client itself stored ZERO cookies in its internal jar
                assert list(gateway_app.state.control_http_client.cookies.jar) == []
                assert list(gateway_app.state.http_client.cookies.jar) == []

                # Visitor B (separate browser, no cookies) MUST see ONLY the login page!
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=gateway_app),
                    base_url="http://gateway.public",
                ) as visitor_b:
                    dash_b = await visitor_b.get("/admin")
                    assert "Sign in" in dash_b.text
                    assert "Observability Dashboard" not in dash_b.text

                # Visitor A's own Cookie header still works
                dash_a_again = await visitor_a.get("/admin")
                assert "Observability Dashboard" in dash_a_again.text

    await ctrl_proxy_client.aclose()
    await redis.aclose()


# --- 2. One trace per authenticated outcome; invalid key not traced; cost == budget charge ---


@pytest.mark.asyncio
async def test_one_trace_per_authenticated_outcome_and_cost_matches_budget() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    db = FakeAuthAndTraceDB(rpm=100, blocked_topics=["gambling"])
    exporter = TraceExporter(redis, sleep_fn=_no_sleep)

    class FlexibleAdapter(ProviderAdapter):
        provider_name = "gemini"

        def __init__(self) -> None:
            self.mode = "ok"
            self.repair_step = 0

        async def complete(self, request: dict[str, Any], model: ModelConfig) -> CompletionResult:
            # Topic classifier calls have no response_format; return clean allowed JSON verdict.
            if "Blocked topics:" in str((request.get("messages") or [{}])[-1].get("content", "")):
                return CompletionResult(
                    payload={
                        "id": "cls-1",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": model.id,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"blocked": false, "topic_number": null}'}, "finish_reason": "stop"}],
                    },
                    usage=Usage(10, 4, 14),
                    provider="gemini",
                    model=model.id,
                )
            if self.mode == "503":
                raise ProviderError("server_error", provider="gemini", status=503, message="SECRET_RAW_UPSTREAM_ERR")
            if self.mode == "500_bug":
                raise RuntimeError("unexpected internal crash")
            if self.mode == "repair_ok":
                self.repair_step += 1
                text = "not json" if self.repair_step == 1 else '{"ok": true}'
            elif self.mode == "repair_422":
                text = "still bad json"
            else:
                text = "Hello world"
            usage = Usage(12, 8, 20)
            return CompletionResult(
                payload={
                    "id": "cmpl-1",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model.id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                },
                usage=usage,
                provider="gemini",
                model=model.id,
            )

        async def stream(self, request: dict[str, Any], model: ModelConfig) -> AsyncIterator[StreamChunk]:
            if self.mode == "stream_fail":
                yield StreamChunk(
                    data={
                        "id": "s1",
                        "object": "chat.completion.chunk",
                        "created": 1,
                        "model": model.id,
                        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Partial "}, "finish_reason": None}],
                    }
                )
                raise ProviderError("stream_error", provider="gemini", message="RAW_STREAM_SECRET")
            yield StreamChunk(
                data={
                    "id": "s1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": model.id,
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Stream ok"}, "finish_reason": None}],
                }
            )
            yield StreamChunk(
                data={
                    "id": "s1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": model.id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )
            yield StreamChunk(
                data={
                    "id": "s1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": model.id,
                    "choices": [],
                    "usage": {"prompt_tokens": 14, "completion_tokens": 6, "total_tokens": 20},
                },
                is_usage_only=True,
                usage=Usage(14, 6, 20),
            )

    adapter = FlexibleAdapter()
    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={"gemini": adapter},
        trace_exporter=exporter,
        sleep_fn=_no_sleep,
        rng_fn=lambda: 0.0,
    )
    auth_h = {"Authorization": f"Bearer {TEST_KEY}"}
    yyyymm = ist_month_info(int(time.time() * 1000))[0]

    async def _settled_inr() -> int:
        if app.state.background_tasks:
            await asyncio.gather(*list(app.state.background_tasks), return_exceptions=True)
        return int(await redis.get(f"bud:1:{yyyymm}:inr") or 0)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            # 0. Invalid key -> 401, NOT traced!
            r_401 = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": "Bearer wrong_key"},
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_401.status_code == 401
            assert "x-tomato-trace-id" not in r_401.headers

            # 1. Plain success (200) -> cost == budget delta, ttft_ms is None, id & overhead match
            b0 = await _settled_inr()
            r_plain = await client.post(
                "/v1/chat/completions",
                headers={**auth_h, "X-Tomato-Trace-Group": "grp:9876543210"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "Cacheable Q"}]},
            )
            b1 = await _settled_inr()
            plain_charge = b1 - b0
            assert r_plain.status_code == 200 and plain_charge > 0

            # 2. Cache hit (200) -> 0 cost, 0 tokens, budget unchanged!
            r_hit = await client.post(
                "/v1/chat/completions",
                headers=auth_h,
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "Cacheable Q"}]},
            )
            b2 = await _settled_inr()
            assert r_hit.status_code == 200 and r_hit.headers["X-Tomato-Cache"] == "HIT"
            assert b2 == b1

            # 3. Stream success (200) -> ttft_ms set, cost == budget delta
            r_stream = await client.post(
                "/v1/chat/completions",
                headers=auth_h,
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "Stream Q"}], "stream": True},
            )
            b3 = await _settled_inr()
            stream_charge = b3 - b2
            assert r_stream.status_code == 200 and stream_charge > 0

            # 4. Schema repair (2 calls) -> trace cost == sum of BOTH budget settlements!
            adapter.mode = "repair_ok"
            adapter.repair_step = 0
            r_rep = await client.post(
                "/v1/chat/completions",
                headers=auth_h,
                json={
                    "model": "gemini-3.5-flash-lite",
                    "messages": [{"role": "user", "content": "Return JSON"}],
                    "response_format": {"type": "json_object"},
                },
            )
            b4 = await _settled_inr()
            repair_charge = b4 - b3
            assert r_rep.status_code == 200 and repair_charge == plain_charge * 2

            # 5. Schema 422 after repair -> 422 with X-Tomato-Trace-Id
            adapter.mode = "repair_422"
            r_422 = await client.post(
                "/v1/chat/completions",
                headers=auth_h,
                json={
                    "model": "gemini-3.5-flash-lite",
                    "messages": [{"role": "user", "content": "Bad JSON"}],
                    "response_format": {"type": "json_object"},
                },
            )
            b5 = await _settled_inr()
            assert r_422.status_code == 422
            assert r_422.headers.get("X-Tomato-Trace-Id", "").startswith("tr_")

            # 6. Malformed body 400 (before redaction -> redacted_request is None) & blocked topic 400
            r_400_body = await client.post(
                "/v1/chat/completions",
                headers=auth_h,
                json={"model": "auto", "messages": []},
            )
            assert r_400_body.status_code == 400
            assert r_400_body.headers.get("X-Tomato-Trace-Id", "").startswith("tr_")

            r_400_topic = await client.post(
                "/v1/chat/completions",
                headers=auth_h,
                json={"model": "auto", "messages": [{"role": "user", "content": "Tips on gambling"}]},
            )
            assert r_400_topic.status_code == 400
            assert r_400_topic.headers.get("X-Tomato-Trace-Id", "").startswith("tr_")

            # 7. All providers failed 503 -> short fixed outcome words, never raw error message
            adapter.mode = "503"
            r_503 = await client.post(
                "/v1/chat/completions",
                headers={**auth_h, "X-Tomato-Cache": "bypass"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "Fail me"}]},
            )
            assert r_503.status_code == 503
            assert r_503.headers.get("X-Tomato-Trace-Id", "").startswith("tr_")

            # 8. Mid-stream failure after HTTP 200 -> status 502, error_code "stream_failed"
            adapter.mode = "stream_fail"
            b_pre_sf = await _settled_inr()
            r_sfail = await client.post(
                "/v1/chat/completions",
                headers={**auth_h, "X-Tomato-Cache": "bypass"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "Break stream"}], "stream": True},
            )
            b_post_sf = await _settled_inr()
            sfail_charge = b_post_sf - b_pre_sf
            assert r_sfail.status_code == 200

            # 9. Budget 429
            await redis.set(f"bud:1:{yyyymm}:inr", "50000000")
            r_429 = await client.post(
                "/v1/chat/completions",
                headers=auth_h,
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "Over budget"}]},
            )
            assert r_429.status_code == 429
            assert r_429.headers.get("X-Tomato-Trace-Id", "").startswith("tr_")
            await redis.set(f"bud:1:{yyyymm}:inr", str(b_post_sf))

            # 10. Unexpected 500 bug -> status 500, error_code "internal_error"
            adapter.mode = "500_bug"
            r_500 = await client.post(
                "/v1/chat/completions",
                headers={**auth_h, "X-Tomato-Cache": "bypass"},
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "Crash"}]},
            )
            assert r_500.status_code == 500
            assert r_500.headers.get("X-Tomato-Trace-Id", "").startswith("tr_")

    # Lifespan shutdown flushed all 11 authenticated traces (r_401 was not traced)!
    traces = await _read_stream_traces(redis)
    assert len(traces) == 11
    by_id = {t["id"]: t for t in traces}
    assert len(by_id) == 11

    t_plain = by_id[r_plain.headers["X-Tomato-Trace-Id"]]
    assert t_plain["status"] == 200
    assert t_plain["ttft_ms"] is None
    assert t_plain["overhead_ms"] == int(r_plain.headers["X-Tomato-Overhead-Ms"])
    assert t_plain["cost_micro_inr"] == plain_charge
    assert t_plain["trace_group"] == "grp:[PHONE]"

    t_hit = by_id[r_hit.headers["X-Tomato-Trace-Id"]]
    assert t_hit["cache_status"] == "HIT"
    assert t_hit["cost_micro_inr"] == 0
    assert t_hit["input_tokens"] == 0 and t_hit["output_tokens"] == 0

    t_stream = by_id[r_stream.headers["X-Tomato-Trace-Id"]]
    assert t_stream["ttft_ms"] is not None
    assert t_stream["cost_micro_inr"] == stream_charge

    t_rep = by_id[r_rep.headers["X-Tomato-Trace-Id"]]
    assert t_rep["cost_micro_inr"] == repair_charge
    assert t_rep["input_tokens"] == 24 and t_rep["output_tokens"] == 16

    t_400_body = by_id[r_400_body.headers["X-Tomato-Trace-Id"]]
    assert t_400_body["status"] == 400 and t_400_body["redacted_request"] is None

    t_503 = by_id[r_503.headers["X-Tomato-Trace-Id"]]
    assert t_503["status"] == 503
    assert all(a["outcome"] == "server_error" for a in t_503["attempts"])
    assert "SECRET_RAW_UPSTREAM_ERR" not in json.dumps(t_503)

    t_sfail = by_id[r_sfail.headers["X-Tomato-Trace-Id"]]
    assert t_sfail["status"] == 502 and t_sfail["error_code"] == "stream_failed"
    assert t_sfail["cost_micro_inr"] == sfail_charge
    assert "RAW_STREAM_SECRET" not in json.dumps(t_sfail)

    t_500 = by_id[r_500.headers["X-Tomato-Trace-Id"]]
    assert t_500["status"] == 500 and t_500["error_code"] == "internal_error"

    await redis.aclose()


# --- 3. Disconnect trace (499, partial cost), PII at 4 KB cutoff, NULs, full queue, failing Redis ---


@pytest.mark.asyncio
async def test_disconnect_499_pii_at_4kb_cutoff_nuls_full_queue_and_redis_outage() -> None:
    # A. Phone number straddling the 4096-byte truncation point + NULs + invalid surrogate
    boundary_answer = ("A" * 4091) + "9876543210" + "\x00\ud800" + ("B" * 200)
    sanitized_ans = sanitize_trace_response(boundary_answer, max_bytes=4096)
    assert sanitized_ans is not None
    assert "987654" not in sanitized_ans
    assert "3210" not in sanitized_ans
    assert "\x00" not in sanitized_ans
    assert len(sanitized_ans.encode("utf-8")) <= 4096

    huge_req = {
        "model": "auto\x00",
        "messages": [
            {"role": "user", "content": ("X" * 4090) + "alice@example.com and 9876543210" + ("Y" * 1000)}
        ],
    }
    sanitized_req = sanitize_trace_request(huge_req, max_bytes=4096)
    assert sanitized_req is not None
    encoded_req = json.dumps(sanitized_req, ensure_ascii=False)
    assert "alice@example.com" not in encoded_req
    assert "987654" not in encoded_req
    assert "\x00" not in encoded_req
    assert "\\u0000" not in encoded_req
    assert len(encoded_req.encode("utf-8")) <= 4096

    assert sanitize_trace_group("valid_group-1.2:3") == "valid_group-1.2:3"
    assert sanitize_trace_group("bad group with spaces") is None
    assert sanitize_trace_group("x" * 65) is None
    assert sanitize_trace_group("<script>") is None
    assert clean_pg_text("hi\x00there") == "hithere"

    # B. Mid-stream client disconnect -> 499 "client_disconnected" with exact partial budget charge
    from gateway.breaker import BreakerDecision, CircuitBreaker
    from gateway.budget import Reservation
    from gateway.execution import CallContext, LiveStream, ProviderCall, TeamHold
    from gateway.traces import TraceRecorder
    from gateway.usage import StreamMeter
    from shared.models import get_model_registry

    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    exporter = TraceExporter(redis, maxsize=2, sleep_fn=_no_sleep)
    budget = BudgetManager(redis)
    yyyymm = ist_month_info(int(time.time() * 1000))[0]
    await redis.set(f"bud:1:{yyyymm}:inr", "0")
    await redis.set(f"bud:1:{yyyymm}:tok", "0")

    class DisconnectAfterFirst:
        async def is_disconnected(self) -> bool:
            return True  # Disconnects right after buffered first chunk is yielded

    async def never_pulled() -> AsyncIterator[StreamChunk]:
        yield StreamChunk(data={})  # pragma: no cover

    model = get_model_registry().get_model("gemini-3.5-flash-lite")
    assert model is not None
    from gateway.auth import AuthContext

    auth_ctx = AuthContext(10, 1, "t1", 60, 20_000_000, None, [], True, 0.90, 3600, None, [])
    bg: set[asyncio.Task[Any]] = set()
    rec = TraceRecorder(auth_ctx=auth_ctx, exporter=exporter, request_start=time.perf_counter())
    rec.set_request_meta(requested_model=model.id, is_stream=True)
    req_dict = {"messages": [{"role": "user", "content": "hi"}]}
    res_handle = await budget.reserve_team_budget(
        team_id=1, budget_micro_inr=20_000_000, token_budget=None, reserve_inr=50_000, reserve_tok=500
    )
    ctx = CallContext(
        raw_request=DisconnectAfterFirst(),  # type: ignore[arg-type]
        candidates=[model],
        adapters={},
        first_choice_id=model.id,
        chaos_provider=None,
        team_id=1,
        budget_micro_inr=20_000_000,
        token_budget=None,
        usd_inr=90,
        deadline=time.monotonic() + 30.0,
        request_start=time.perf_counter(),
        trace_id=rec.trace_id,
        cache_status="MISS",
        redis_client=redis,
        redis_state={"ok": True},
        breaker=CircuitBreaker(redis),
        budget=budget,
        background_tasks=bg,
        sleep_fn=_no_sleep,
        rng_fn=lambda: 0.0,
        recorder=rec,
    )
    call = ProviderCall(ctx, req_dict, TeamHold(res_handle, 10, 100), stream=True)
    meter = StreamMeter()
    chunk1 = StreamChunk(
        data={
            "id": "1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": model.id,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Partial text"}, "finish_reason": None}],
        }
    )
    meter.add(chunk1)
    idx = rec.add_attempt(provider=model.provider, model=model.id, outcome="ok", ms=5)
    live = LiveStream(
        call, model, BreakerDecision(allowed=True, state="closed"), never_pulled(), meter, [chunk1], None, attempt_index=idx
    )
    _ = [ev async for ev in live.events(include_usage=False)]
    if bg:
        await asyncio.gather(*list(bg), return_exceptions=True)

    settled_disconnect_inr = int(await redis.get(f"bud:1:{yyyymm}:inr") or 0)
    assert settled_disconnect_inr > 0

    # C. Full queue (maxsize=2): 1 trace already queued -> add 1 more (ok), 3rd drops immediately!
    assert exporter.qsize == 1
    assert exporter.enqueue({"id": "tr_2", "status": 200}) is True
    assert exporter.enqueue({"id": "tr_3_dropped", "status": 200}) is False
    assert exporter.dropped_count == 1

    # D. Failing Redis recovers: sender retries without losing the 2 queued traces or dropped count
    flaky_calls = 0
    orig_xadd = redis.xadd

    async def flaky_xadd(*args: Any, **kwargs: Any) -> Any:
        nonlocal flaky_calls
        flaky_calls += 1
        if flaky_calls == 1:
            raise ConnectionError("redis temporarily down")
        return await orig_xadd(*args, **kwargs)

    # Disable pipeline briefly so flaky_xadd is exercised directly
    exporter_flaky = TraceExporter(redis, maxsize=10, sleep_fn=_no_sleep)
    await exporter.shutdown(timeout_s=2.0)
    assert int(await redis.get(DROPPED_TRACES_KEY) or 0) == 1
    stream_items = await _read_stream_traces(redis)
    disc_trace = next(t for t in stream_items if t["id"] == rec.trace_id)
    assert disc_trace["status"] == 499
    assert disc_trace["error_code"] == "client_disconnected"
    assert disc_trace["cost_micro_inr"] == settled_disconnect_inr

    # Verify retry loop on transient Redis error
    class NoPipeFlakyRedis:
        def __init__(self) -> None:
            self.attempts = 0
            self.saved: list[str] = []

        async def xadd(self, _s: str, fields: dict[str, str], **_kw: Any) -> str:
            self.attempts += 1
            if self.attempts <= 2:
                raise ConnectionError("redis blip")
            self.saved.append(fields["payload"])
            return "1-0"

    flaky_r = NoPipeFlakyRedis()
    exp2 = TraceExporter(flaky_r, sleep_fn=_no_sleep)
    exp2.start()
    exp2.enqueue({"id": "tr_retry_ok", "status": 200})
    await exp2.shutdown(timeout_s=2.0)
    assert flaky_r.attempts == 3
    assert len(flaky_r.saved) == 1

    await exporter_flaky.shutdown(timeout_s=1.0)
    await redis.aclose()


# --- 4. Worker: ACK after commit, dedup, XAUTOCLAIM crash recovery, bad row/deleted FK, DB down ---


@pytest.mark.asyncio
async def test_worker_commit_before_ack_dedup_autoclaim_bad_row_fk_and_db_outage() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    db = FakeAuthAndTraceDB()

    def _trace_payload(tid: str, *, team_id: int = 1, key_id: int = 10) -> dict[str, str]:
        return {
            "payload": json.dumps(
                {
                    "id": tid,
                    "team_id": team_id,
                    "key_id": key_id,
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "status": 200,
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cost_micro_inr": 1000,
                    "latency_ms": 50,
                    "overhead_ms": 4,
                    "cache_status": "MISS",
                    "fallback": False,
                    "attempts": [{"provider": "gemini", "model": "m1", "outcome": "ok", "ms": 45}],
                }
            )
        }

    # A. Verify XACK is NOT called before commit, and IS called after commit
    worker_a = TraceWorker(
        redis_client=redis,
        db_pool=db,
        consumer_name="worker-a",
        block_ms=20,
        min_idle_ms=5,
        sleep_fn=_no_sleep,
    )
    await worker_a.ensure_group()
    await redis.xadd(TRACE_STREAM_KEY, _trace_payload("tr_commit_order"))

    pending_during_commit: list[int] = []

    def _check_pending_at_commit() -> None:
        # Synchronous hook right as transaction commits (before XACK runs!)
        pending_during_commit.append(len(db.traces))

    db.on_commit_callback = _check_pending_at_commit

    # When DB is down, message stays unacknowledged in PEL (never dropped!)
    db.down = True
    ok_down = await worker_a.step()
    assert ok_down is False
    assert len(db.traces) == 0
    summary_down = await redis.xpending(TRACE_STREAM_KEY, TRACE_GROUP_NAME)
    assert summary_down["pending"] == 1

    # DB comes back -> buffered entry commits and THEN acknowledges!
    db.down = False
    ok_up = await worker_a.step()
    assert ok_up is True
    assert pending_during_commit == [1]
    assert "tr_commit_order" in db.traces
    summary_up = await redis.xpending(TRACE_STREAM_KEY, TRACE_GROUP_NAME)
    assert summary_up["pending"] == 0
    db.on_commit_callback = None

    # B. Duplicate delivery of same trace ID -> ON CONFLICT DO NOTHING -> still 1 row
    await redis.xadd(TRACE_STREAM_KEY, _trace_payload("tr_commit_order"))
    await worker_a.step()
    assert len(db.traces) == 1

    # C. Crashed worker leaves unacknowledged message -> worker-b recovers via XAUTOCLAIM
    await redis.xadd(TRACE_STREAM_KEY, _trace_payload("tr_crashed_1"))
    # Simulate worker-crashed reading without acknowledging
    _ = await redis.xreadgroup(
        TRACE_GROUP_NAME, "worker-crashed", {TRACE_STREAM_KEY: ">"}, count=1
    )
    assert (await redis.xpending(TRACE_STREAM_KEY, TRACE_GROUP_NAME))["pending"] == 1
    await asyncio.sleep(0.02)  # Exceed min_idle_ms=5

    worker_b = TraceWorker(
        redis_client=redis,
        db_pool=db,
        consumer_name="worker-b",
        block_ms=20,
        min_idle_ms=5,
        sleep_fn=_no_sleep,
    )
    assert await worker_b.reclaim_abandoned() is True
    assert "tr_crashed_1" in db.traces
    assert (await redis.xpending(TRACE_STREAM_KEY, TRACE_GROUP_NAME))["pending"] == 0

    # D. Mixed batch: 1 bad unrecoverable row + 1 deleted-team FK row + 1 malformed JSON + 1 healthy row
    db.reject_trace_ids.add("tr_poison_data")
    await redis.xadd(TRACE_STREAM_KEY, {"payload": "{not-valid-json"})
    await redis.xadd(TRACE_STREAM_KEY, _trace_payload("tr_poison_data"))
    await redis.xadd(TRACE_STREAM_KEY, _trace_payload("tr_deleted_team", team_id=999, key_id=999))
    await redis.xadd(TRACE_STREAM_KEY, _trace_payload("tr_healthy_sibling"))

    assert await worker_b.step() is True
    assert "tr_healthy_sibling" in db.traces
    assert "tr_deleted_team" in db.traces
    # Deleted team/key stored with null team_id and null key_id!
    assert db.traces["tr_deleted_team"]["team_id"] is None
    assert db.traces["tr_deleted_team"]["key_id"] is None
    assert "tr_poison_data" not in db.traces
    assert worker_b.skipped_count == 2  # 1 malformed JSON + 1 rejected data row
    assert int(await redis.get(SKIPPED_TRACES_KEY) or 0) == 2

    # E. Idle step makes ZERO Postgres queries (so Neon can sleep)
    acquires_before = db.acquire_count
    assert await worker_b.step() is True
    assert db.acquire_count == acquires_before

    # F. create_pool_with_retries survives initial Postgres startup failures
    tries = 0

    async def flaky_pool_factory(_cfg: Settings) -> str:
        nonlocal tries
        tries += 1
        if tries < 3:
            raise ConnectionError("db still booting")
        return "pool-ready"

    pool_res = await create_pool_with_retries(
        Settings(), asyncio.Event(), pool_factory=flaky_pool_factory
    )
    assert pool_res == "pool-ready" and tries == 3

    await redis.aclose()


# --- 5. Control auth: forged/changed/expired cookies, login limit, CSRF, and XSS HTML escaping ---


@pytest.mark.asyncio
async def test_control_cookies_rate_limit_csrf_and_trace_html_escaping() -> None:
    now_box = [1_800_000_000.0]
    cfg = Settings(
        admin_password="admin-strong-pw",
        judge_password="judge-strong-pw",
        session_secret="test-hmac-secret-key-for-signing",
    )

    # A. Forged, altered-role, and expired cookies are all rejected
    cookie_val, session = create_session_cookie_value(cfg, role="judge", now_s=int(now_box[0]))
    assert verify_session_cookie_value(cfg, cookie_val, now_s=int(now_box[0])) == session

    # Forged signature
    b64_part, sig_part = cookie_val.split(".")
    forged = f"{b64_part}.{'0' * len(sig_part)}"
    assert verify_session_cookie_value(cfg, forged, now_s=int(now_box[0])) is None

    # Tampered payload (attempting privilege escalation judge -> admin with original sig)
    tampered_payload = base64.urlsafe_b64encode(
        json.dumps({"exp": session.exp, "role": "admin", "sid": session.sid}).encode()
    ).decode().rstrip("=")
    assert verify_session_cookie_value(cfg, f"{tampered_payload}.{sig_part}", now_s=int(now_box[0])) is None

    # Expired after 12 hours
    assert verify_session_cookie_value(cfg, cookie_val, now_s=int(now_box[0]) + 12 * 3600 + 1) is None

    # Blank SESSION_SECRET disables login completely
    disabled_app = create_control_app(settings=Settings(admin_password="pw", session_secret=""))
    async with disabled_app.router.lifespan_context(disabled_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=disabled_app), base_url="http://control"
        ) as c_dis:
            p = await c_dis.get("/admin")
            assert "Login is disabled" in p.text
            r_dis = await c_dis.post("/admin/login", data={"role": "admin", "password": "pw"})
            assert r_dis.status_code == 403

    # B. CSRF, login rate limit (ignoring spoofed X-Forwarded-For!), and XSS escaping
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    db = FakeAuthAndTraceDB()
    xss_payload = "<script>alert('pwned')</script><img src=x onerror=alert(1)>"
    db.traces["tr_xss_1"] = {
        "id": "tr_xss_1",
        "team_id": 1,
        "key_id": 10,
        "trace_group": "grp_1",
        "ts": datetime.fromtimestamp(now_box[0] - 10, tz=timezone.utc),
        "route": "default",
        "policy": "cheapest",
        "requested_model": xss_payload,
        "provider": "gemini",
        "model": None,
        "prompt_name": None,
        "prompt_version": None,
        "status": 200,
        "error_code": None,
        "input_tokens": 10,
        "output_tokens": 5,
        "usage_estimated": False,
        "cost_micro_inr": 2500,
        "latency_ms": 120,
        "ttft_ms": None,
        "overhead_ms": 5,
        "cache_status": "MISS",
        "fallback": False,
        "attempts": json.dumps([{"provider": "gemini", "model": "gemini-3.5-flash-lite", "outcome": "ok", "ms": 115}]),
        "redacted_request": json.dumps({"messages": [{"role": "user", "content": xss_payload}]}),
        "redacted_response": xss_payload,
    }

    ctrl_app = create_control_app(
        settings=cfg,
        db_pool=db,
        redis_client=redis,
        clock_fn=lambda: now_box[0],
    )
    async with ctrl_app.router.lifespan_context(ctrl_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=ctrl_app), base_url="https://control.example"
        ) as client:
            # Missing CSRF on login -> 403
            r_no_csrf = await client.post(
                "/admin/login",
                data={"role": "judge", "password": "judge-strong-pw"},
            )
            assert r_no_csrf.status_code == 403

            login_get = await client.get("/admin")
            csrf = _extract_csrf(login_get.text)

            # 5 wrong attempts for "judge" with rotating spoofed X-Forwarded-For headers -> 6th is 429!
            for i in range(5):
                r_fail = await client.post(
                    "/admin/login",
                    headers={"X-Forwarded-For": f"203.0.113.{i + 1}"},
                    data={"role": "judge", "password": "wrong-password", "csrf_token": csrf},
                )
                assert r_fail.status_code == 401

            # 6th attempt for "judge" EVEN WITH RIGHT PASSWORD and fresh X-Forwarded-For -> 429!
            r_locked = await client.post(
                "/admin/login",
                headers={"X-Forwarded-For": "198.51.100.99"},
                data={"role": "judge", "password": "judge-strong-pw", "csrf_token": csrf},
            )
            assert r_locked.status_code == 429
            assert int(r_locked.headers["Retry-After"]) > 0

            # Meanwhile "admin" role is NOT locked out; HTTPS sets Secure; HttpOnly; SameSite=Lax; Path=/admin
            r_admin = await client.post(
                "/admin/login",
                data={"role": "admin", "password": "admin-strong-pw", "csrf_token": csrf},
            )
            assert r_admin.status_code == 303
            set_cookie_hdr = r_admin.headers.get("set-cookie", "")
            assert "HttpOnly" in set_cookie_hdr
            assert "Path=/admin" in set_cookie_hdr
            assert "SameSite=lax" in set_cookie_hdr or "SameSite=Lax" in set_cookie_hdr
            assert "Secure" in set_cookie_hdr

            # Dashboard renders cleanly
            r_dash = await client.get("/admin?range=24h")
            assert r_dash.status_code == 200
            assert "default-src 'none'" in r_dash.headers["Content-Security-Policy"]
            assert "Observability Dashboard" in r_dash.text

            # Traces list and detail escape raw HTML/script payloads
            r_list = await client.get("/admin/traces")
            assert r_list.status_code == 200
            assert "<script>" not in r_list.text
            assert "&lt;script&gt;" in r_list.text

            r_detail = await client.get("/admin/traces/tr_xss_1")
            assert r_detail.status_code == 200
            assert "<script>" not in r_detail.text
            assert "<img src=x" not in r_detail.text
            assert "&lt;script&gt;alert(&#39;pwned&#39;)&lt;/script&gt;" in r_detail.text
            assert "default-src 'none'" in r_detail.headers["Content-Security-Policy"]

            # Logout without CSRF -> 403; with valid CSRF -> 303 and clears session
            r_logout_bad = await client.post("/admin/logout", data={"csrf_token": "wrong"})
            assert r_logout_bad.status_code == 403

            logout_csrf = _extract_csrf(r_dash.text)
            r_logout_ok = await client.post("/admin/logout", data={"csrf_token": logout_csrf})
            assert r_logout_ok.status_code == 303

    await redis.aclose()


# --- 6. Unusual input never becomes a 500, a false cache miss, or a failed request ---


@pytest.mark.asyncio
async def test_rejected_requests_are_not_cache_misses_and_deep_json_is_400() -> None:
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    exporter = TraceExporter(redis, sleep_fn=_no_sleep)
    app = create_app(
        settings=Settings(),
        db_pool=FakeAuthAndTraceDB(rpm=2),
        redis_client=redis,
        providers={},
        trace_exporter=exporter,
        sleep_fn=_no_sleep,
    )
    headers = {"Authorization": f"Bearer {TEST_KEY}"}
    too_deep = '{"model":"auto","messages":' + "[" * 200_000 + "]" * 200_000 + "}"
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://gateway",
        ) as client:
            deep = await client.post("/v1/chat/completions", headers=headers, content=too_deep)

    assert deep.status_code == 400
    assert deep.json()["error"]["code"] == "invalid_request"
    traces = [json.loads(fields["payload"]) for _, fields in await redis.xrange("traces")]
    assert [(t["status"], t["cache_status"]) for t in traces] == [(400, "BYPASS")]
    await redis.aclose()


@pytest.mark.asyncio
async def test_answer_with_only_a_tool_call_is_returned_and_traced() -> None:
    """Real providers send ``content: null`` when the model only calls a tool."""
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_order", "arguments": '{"order_id": "TOM-1001"}'},
    }
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    app = create_app(
        settings=Settings(),
        db_pool=FakeAuthAndTraceDB(),
        redis_client=redis,
        providers={"gemini": MockProviderAdapter(provider_name="gemini", tool_calls=[call])},
        trace_exporter=TraceExporter(redis, sleep_fn=_no_sleep),
        sleep_fn=_no_sleep,
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://gateway",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Where is TOM-1001?"}],
                    "tools": [{"type": "function", "function": {"name": "get_order"}}],
                },
            )

    assert response.status_code == 200
    message = response.json()["choices"][0]["message"]
    assert message["content"] is None
    assert message["tool_calls"] == [call]
    traces = [json.loads(fields["payload"]) for _, fields in await redis.xrange("traces")]
    assert [trace["status"] for trace in traces] == [200]
    assert "order_id" in json.dumps(traces[0])  # Only the answer contains this.
    await redis.aclose()


def test_trace_problem_never_raises_into_the_request(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: Any, **_kwargs: Any) -> None:
        raise RecursionError

    monkeypatch.setattr("gateway.traces.sanitize_trace_request", broken)
    recorder = TraceRecorder(
        auth_ctx=AuthContext(
            key_id=1,
            team_id=1,
            team_name="Test team",
            rpm=60,
            budget_micro_inr=1,
            token_budget=None,
            blocked_topics=[],
            cache_enabled=False,
            cache_threshold=0.9,
            cache_ttl_s=60,
            default_route_id=None,
        ),
        exporter=TraceExporter(None),
        request_start=time.perf_counter(),
    )
    assert recorder.finish(status=200) is None


def test_odd_characters_and_huge_filters_are_rejected_cleanly() -> None:
    cfg = Settings(admin_password="pw", session_secret="test-hmac-secret-key-for-signing")
    good, session = create_session_cookie_value(cfg, role="admin", now_s=1_800_000_000)
    for bad in ("é.é", "a.é", good + "é"):
        assert verify_session_cookie_value(cfg, bad, now_s=1_800_000_000) is None
    assert verify_session_csrf(cfg, session, "é") is False
    assert _parse_optional_int("99999999999999999999") is None
    assert _parse_optional_int("42") == 42


@pytest.mark.asyncio
async def test_proxy_forwards_non_ascii_cookie_without_error() -> None:
    cfg = Settings(admin_password="pw", session_secret="test-hmac-secret-key-for-signing")
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    control = create_control_app(cfg, db_pool=FakeAuthAndTraceDB(), redis_client=redis)
    gateway = create_app(
        settings=cfg,
        db_pool=FakeAuthAndTraceDB(),
        redis_client=redis,
        providers={},
        control_http_client=httpx.AsyncClient(transport=httpx.ASGITransport(app=control)),
    )
    async with (
        control.router.lifespan_context(control),
        gateway.router.lifespan_context(gateway),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=gateway, raise_app_exceptions=False),
            base_url="http://gateway",
        ) as client,
    ):
        page = await client.get("/admin", headers={"Cookie": "tomato_session=é.é".encode()})

    assert page.status_code == 200
    assert 'name="password"' in page.text
    await redis.aclose()
