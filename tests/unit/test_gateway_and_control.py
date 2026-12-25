"""Unit tests for gateway endpoints, stream errors, schema handling, proxy, and control eval hooks."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from control.app import create_control_app
from gateway.app import MAX_REQUEST_BYTES, create_app
from gateway.auth import hash_api_key
from gateway.providers.base import ProviderError
from gateway.providers.mock import MockProviderAdapter
from shared.config import Settings

TEST_KEY = "tom_test_valid_api_key_42"
TEST_KEY_HASH = hash_api_key(TEST_KEY)


class FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def ping(self) -> bool:
        return True

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.store[key] = value
        return True


class FakeAuthDB:
    """In-memory DB supporting auth lookups and control /api/eval/team transactions."""

    def __init__(self) -> None:
        self.teams: dict[int, dict[str, Any]] = {
            1: {
                "id": 1,
                "name": "seed-team",
                "default_route_id": 1,
                "budget_micro_inr": 20_000_000,
                "token_budget": None,
                "blocked_topics": [],
                "cache_enabled": True,
                "cache_threshold": 0.90,
                "cache_ttl_s": 3600,
            }
        }
        self.routes: dict[int, dict[str, Any]] = {
            1: {"id": 1, "team_id": 1, "name": "default", "policy": "cheapest"}
        }
        self.keys: dict[str, dict[str, Any]] = {
            TEST_KEY_HASH: {
                "id": 1,
                "team_id": 1,
                "key_hash": TEST_KEY_HASH,
                "prefix": TEST_KEY[:12],
                "rpm": 60,
                "revoked_at": None,
            }
        }
        self.transaction_count = 0
        self.queries_in_last_tx: list[str] = []

    @asynccontextmanager
    async def acquire(self):
        yield _FakeConn(self)


class _FakeConn:
    def __init__(self, db: FakeAuthDB) -> None:
        self._db = db
        self._in_tx = False

    @asynccontextmanager
    async def transaction(self):
        self._db.transaction_count += 1
        self._db.queries_in_last_tx = []
        self._in_tx = True
        try:
            yield
        finally:
            self._in_tx = False

    async def fetchrow(self, query: str, key_hash: str) -> dict[str, Any] | None:
        key_rec = self._db.keys.get(key_hash)
        if not key_rec:
            return None
        team = self._db.teams[key_rec["team_id"]]
        return {
            "key_id": key_rec["id"],
            "team_id": key_rec["team_id"],
            "rpm": key_rec["rpm"],
            "revoked_at": key_rec["revoked_at"],
            "team_name": team["name"],
            "budget_micro_inr": team["budget_micro_inr"],
            "token_budget": team["token_budget"],
            "blocked_topics": team["blocked_topics"],
            "cache_enabled": team["cache_enabled"],
            "cache_threshold": team["cache_threshold"],
            "cache_ttl_s": team["cache_ttl_s"],
            "default_route_id": team["default_route_id"],
        }

    async def fetchval(self, query: str, *args: Any) -> Any:
        if self._in_tx:
            self._db.queries_in_last_tx.append(query.strip().splitlines()[0])
        if "INSERT INTO teams" in query:
            new_id = max(self._db.teams.keys(), default=0) + 1
            self._db.teams[new_id] = {
                "id": new_id,
                "name": args[0],
                "default_route_id": None,
                "budget_micro_inr": args[1],
                "token_budget": None,
                "blocked_topics": list(args[2]),
                "cache_enabled": True,
                "cache_threshold": 0.90,
                "cache_ttl_s": 3600,
            }
            return new_id
        if "INSERT INTO routes" in query:
            new_id = max(self._db.routes.keys(), default=0) + 1
            self._db.routes[new_id] = {
                "id": new_id,
                "team_id": args[0],
                "name": "default",
                "policy": "cheapest",
            }
            return new_id
        return 1

    async def execute(self, query: str, *args: Any) -> str:
        if self._in_tx:
            self._db.queries_in_last_tx.append(query.strip().splitlines()[0])
        if "UPDATE teams SET default_route_id" in query:
            route_id, team_id = args
            self._db.teams[team_id]["default_route_id"] = route_id
        elif "INSERT INTO api_keys" in query:
            team_id, key_hash, prefix, rpm = args
            new_id = len(self._db.keys) + 1
            self._db.keys[key_hash] = {
                "id": new_id,
                "team_id": team_id,
                "key_hash": key_hash,
                "prefix": prefix,
                "rpm": rpm,
                "revoked_at": None,
            }
        return "OK"


@pytest.mark.asyncio
async def test_gateway_chat_completions_routing_headers_schema_and_validation() -> None:
    db = FakeAuthDB()
    gemini_mock = MockProviderAdapter(provider_name="gemini", reply_text="from gemini")
    groq_mock = MockProviderAdapter(provider_name="groq", reply_text="from groq")

    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=FakeRedis(),
        providers={"gemini": gemini_mock, "groq": groq_mock},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            auth_headers = {"Authorization": f"Bearer {TEST_KEY}"}

            # 1. Known model routes to its provider
            r1 = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "openai/gpt-oss-20b",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert r1.status_code == 200
            assert r1.headers["X-Tomato-Provider"] == "groq"
            assert r1.headers["X-Tomato-Model"] == "openai/gpt-oss-20b"
            assert r1.headers["X-Tomato-Cache"] == "MISS"
            assert r1.headers["X-Tomato-Fallback"] == "false"
            assert r1.headers["X-Tomato-Trace-Id"].startswith("tr_")
            assert int(r1.headers["X-Tomato-Overhead-Ms"]) >= 0

            # 2. auto / unknown model routes to cheapest configured model (gpt-oss-20b)
            r2 = await client.post(
                "/v1/chat/completions",
                headers={**auth_headers, "X-Tomato-Cache": "bypass"},
                json={
                    "model": "auto",
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "hello"}]},
                        {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "f", "arguments": "{}"},
                                }
                            ],
                        },
                        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                    ],
                    "max_tokens": 32,
                    "max_completion_tokens": 64,
                    "some_unknown_vendor_field": True,
                },
            )
            assert r2.status_code == 200
            assert r2.headers["X-Tomato-Provider"] == "groq"
            assert r2.headers["X-Tomato-Model"] == "openai/gpt-oss-20b"
            assert r2.headers["X-Tomato-Cache"] == "BYPASS"

            # 3. Validation error returns 400 invalid_request (NOT FastAPI's 422)
            r_bad = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "auto", "messages": []},
            )
            assert r_bad.status_code == 400
            err_body = r_bad.json()
            assert err_body["error"]["code"] == "invalid_request"
            assert err_body["error"]["param"] == "messages"
            assert TEST_KEY not in r_bad.text

            # 4. GET /v1/models requires auth and returns model list
            r_unauth = await client.get("/v1/models")
            assert r_unauth.status_code == 401
            assert r_unauth.json()["error"]["code"] == "invalid_api_key"

            r_models = await client.get("/v1/models", headers=auth_headers)
            assert r_models.status_code == 200
            ids = {m["id"] for m in r_models.json()["data"]}
            assert "gemini-3.5-flash-lite" in ids
            assert "claude-haiku-5-5" in ids


@pytest.mark.asyncio
async def test_stream_error_before_first_chunk_returns_http_503_and_after_returns_sse_error() -> None:
    db = FakeAuthDB()
    auth_headers = {"Authorization": f"Bearer {TEST_KEY}"}

    # 1. Error BEFORE first chunk -> normal HTTP 503 standard error JSON (NOT 200 SSE)
    failing_before = MockProviderAdapter(
        provider_name="gemini",
        error_before_first_chunk=ProviderError(
            "server_error", provider="gemini", status=503, message="upstream down"
        ),
    )
    app1 = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=FakeRedis(),
        providers={"gemini": failing_before},
    )
    async with app1.router.lifespan_context(app1):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1),
            base_url="http://test",
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert resp.status_code == 503
            assert resp.json()["error"]["code"] == "all_providers_failed"

    # 2. Error AFTER first chunk -> 200 SSE with first chunk, then SSE error event
    failing_after = MockProviderAdapter(
        provider_name="gemini",
        stream_chunks=["first-piece", "second-piece"],
        error_after_first_chunk=ProviderError(
            "stream_error", provider="gemini", message="mid-stream boom"
        ),
    )
    app2 = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=FakeRedis(),
        providers={"gemini": failing_after},
    )
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2),
            base_url="http://test",
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert resp.status_code == 200
            assert "first-piece" in resp.text
            assert '"error"' in resp.text
            assert "mid-stream boom" in resp.text
            assert failing_after.stream_closed is True


@pytest.mark.asyncio
async def test_control_eval_hooks_transaction_bodies_and_disabled_404(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Disabled -> 404
    disabled_app = create_control_app(
        settings=Settings(eval_hooks_enabled=False),
        db_pool=FakeAuthDB(),
    )
    async with disabled_app.router.lifespan_context(disabled_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=disabled_app),
            base_url="http://control",
        ) as client:
            assert (await client.post("/api/eval/team")).status_code == 404
            assert (await client.get("/api/eval/providers")).status_code == 404

    # Enabled -> accepts no body, empty body, and {}; creates team+route+key in ONE transaction
    db = FakeAuthDB()
    enabled_app = create_control_app(
        settings=Settings(
            eval_hooks_enabled=True,
            gemini_api_key="gem_secret",
            groq_api_key="groq_secret",
        ),
        db_pool=db,
    )
    with caplog.at_level(logging.DEBUG):
        async with enabled_app.router.lifespan_context(enabled_app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=enabled_app),
                base_url="http://control",
            ) as client:
                prov = await client.get("/api/eval/providers")
                assert prov.status_code == 200
                assert prov.json() == {"providers": ["gemini", "groq"]}

                r_no_body = await client.post("/api/eval/team")
                r_empty = await client.post("/api/eval/team", content=b"")
                r_empty_json = await client.post("/api/eval/team", json={})

                for r in (r_no_body, r_empty, r_empty_json):
                    assert r.status_code == 200
                    key = r.json()["api_key"]
                    assert key.startswith("tom_eval_")
                    # Raw key is NOT stored in DB or logs
                    assert key not in caplog.text
                    assert hash_api_key(key) in db.keys

    # Verify unique team names, default 20 INR budget, and single transaction per call
    assert db.transaction_count == 3
    assert len(db.queries_in_last_tx) == 4
    created_teams = [t for tid, t in db.teams.items() if tid > 1]
    assert len({t["name"] for t in created_teams}) == 3
    for team in created_teams:
        assert team["budget_micro_inr"] == 20_000_000
        assert team["default_route_id"] is not None


@pytest.mark.asyncio
async def test_gateway_proxy_strips_hop_by_hop_and_host_and_handles_unreachable_control() -> None:
    seen_headers: dict[str, str] = {}

    def control_handler(request: httpx.Request) -> httpx.Response:
        seen_headers.clear()
        seen_headers.update({k.lower(): v for k, v in request.headers.items()})
        return httpx.Response(
            200,
            json={"providers": ["gemini"]},
            headers={"Connection": "keep-alive", "Keep-Alive": "timeout=5", "X-Control": "ok"},
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(control_handler))
    app = create_app(
        settings=Settings(control_url="http://control.internal:8001"),
        db_pool=FakeAuthDB(),
        redis_client=FakeRedis(),
        http_client=mock_http,
        providers={},
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://public.gateway",
        ) as client:
            resp = await client.get(
                "/api/eval/providers",
                headers={
                    "Host": "public.gateway",
                    "Connection": "keep-alive, X-Custom-Hop",
                    "Keep-Alive": "timeout=5",
                    "X-Custom-Hop": "drop-me",
                    "X-Keep-Me": "yes",
                },
            )
            assert resp.status_code == 200
            assert resp.json() == {"providers": ["gemini"]}
            assert resp.headers.get("x-control") == "ok"
            assert "keep-alive" not in resp.headers
            # Verify forwarded request stripped hop-by-hop headers & original Host
            assert seen_headers.get("x-keep-me") == "yes"
            assert "keep-alive" not in seen_headers
            assert "x-custom-hop" not in seen_headers
            assert seen_headers.get("host") == "control.internal:8001"
    await mock_http.aclose()

    # Unreachable control -> 503 standard error
    def failing_control(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    failing_http = httpx.AsyncClient(transport=httpx.MockTransport(failing_control))
    app_down = create_app(
        settings=Settings(control_url="http://control.internal:8001"),
        db_pool=FakeAuthDB(),
        redis_client=FakeRedis(),
        http_client=failing_http,
        providers={},
    )
    async with app_down.router.lifespan_context(app_down):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_down),
            base_url="http://public.gateway",
        ) as client:
            resp = await client.get("/api/eval/providers")
            assert resp.status_code == 503
            assert resp.json()["error"]["code"] == "service_unavailable"
    await failing_http.aclose()


@pytest.mark.asyncio
async def test_gateway_pipeline_edge_cases_and_control_error_paths() -> None:
    from gateway.pipeline import build_provider_adapters
    from shared.models import get_model_registry

    # 1. build_provider_adapters creates all three adapters when keys are configured
    async with httpx.AsyncClient() as http_client:
        adapters = build_provider_adapters(
            Settings(
                free_tier_only=False,
                gemini_api_key="g",
                groq_api_key="q",
                anthropic_api_key="a",
            ),
            get_model_registry(),
            http_client,
        )
        assert set(adapters.keys()) == {"gemini", "groq", "anthropic"}

    # 2. Gateway: unconfigured provider, no providers, non-streaming bad_request, empty stream, 404
    db = FakeAuthDB()
    auth_headers = {"Authorization": f"Bearer {TEST_KEY}"}

    app_empty = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=FakeRedis(),
        providers={},
    )
    async with app_empty.router.lifespan_context(app_empty):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_empty),
            base_url="http://test",
        ) as client:
            r_known = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_known.status_code == 503
            assert r_known.json()["error"]["code"] == "all_providers_failed"

            r_auto = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_auto.status_code == 503

            r_404 = await client.get("/does-not-exist")
            assert r_404.status_code == 404
            assert r_404.json()["error"]["code"] == "not_found"

    # Non-streaming bad_request (400) + include_usage streaming toggle
    bad_req_mock = MockProviderAdapter(
        provider_name="gemini",
        error_before_first_chunk=ProviderError("bad_request", provider="gemini", status=400, message="no prefill"),
    )
    ok_stream_mock = MockProviderAdapter(provider_name="groq", stream_chunks=["hi"])
    app_mixed = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=FakeRedis(),
        providers={"gemini": bad_req_mock, "groq": ok_stream_mock},
    )
    async with app_mixed.router.lifespan_context(app_mixed):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_mixed),
            base_url="http://test",
        ) as client:
            r_400 = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "gemini-3.5-flash-lite", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_400.status_code == 400
            assert r_400.json()["error"]["code"] == "invalid_request"

            r_stream_no_usage = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert r_stream_no_usage.status_code == 200
            assert '"usage"' not in r_stream_no_usage.text
            assert "data: [DONE]" in r_stream_no_usage.text

            r_stream_with_usage = await client.post(
                "/v1/chat/completions",
                headers=auth_headers,
                json={
                    "model": "openai/gpt-oss-20b",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            )
            assert r_stream_with_usage.status_code == 200
            assert '"usage"' in r_stream_with_usage.text

    # 3. Control: /healthz, malformed JSON 400, non-object JSON 400, invalid field 400, DB unavailable 503
    ctrl_app = create_control_app(
        settings=Settings(eval_hooks_enabled=True),
        db_pool=None,
    )
    async with ctrl_app.router.lifespan_context(ctrl_app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=ctrl_app),
            base_url="http://control",
        ) as client:
            h = await client.get("/healthz")
            assert h.status_code == 503

            r_bad_json = await client.post("/api/eval/team", content=b"{not-json")
            assert r_bad_json.status_code == 400
            assert r_bad_json.json()["error"]["code"] == "invalid_request"

            r_list = await client.post("/api/eval/team", json=[1, 2, 3])
            assert r_list.status_code == 400

            r_bad_rpm = await client.post("/api/eval/team", json={"rpm": 0})
            assert r_bad_rpm.status_code == 400
            assert r_bad_rpm.json()["error"]["param"] == "rpm"

            r_no_db = await client.post("/api/eval/team", json={})
            assert r_no_db.status_code == 503
            assert r_no_db.json()["error"]["code"] == "service_unavailable"


@pytest.mark.asyncio
async def test_proxy_blocks_path_escapes_header_removal_and_huge_bodies() -> None:
    """A caller cannot leave the public paths, hide ``Origin``, or send a huge body."""
    seen: list[httpx.Request] = []

    def service(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(service)) as mock_http:
        app = create_app(
            settings=Settings(control_url="http://control:8001", agent_url="http://agent:8002"),
            db_pool=FakeAuthDB(),
            redis_client=FakeRedis(),
            http_client=mock_http,
            providers={},
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://public.gateway"
            ) as client:
                for path in (
                    "/api/%2e%2e/healthz",
                    "/admin/%2E%2E/mcp",
                    "/agent/x/%2e%2e/%2e%2e/healthz",
                    "/api/..%2fhealthz",
                    "/api/%2e%2e%5chealthz",
                ):
                    resp = await client.get(path)
                    assert resp.status_code == 400, path
                    assert resp.json()["error"]["code"] == "invalid_request"
                assert seen == []

                # An encoded "?" stays in the path instead of starting a query.
                await client.get("/admin/prompts/a%3Fb%20c?page=2")
                assert seen[-1].url.raw_path == b"/admin/prompts/a%3Fb%20c?page=2"

                await client.post(
                    "/mcp",
                    headers={
                        "Origin": "https://evil.example",
                        "X-Forwarded-Proto": "https",
                        "Connection": "origin, x-forwarded-proto",
                    },
                )
                assert seen[-1].headers["origin"] == "https://evil.example"
                assert seen[-1].headers["x-forwarded-proto"] == "https"

                forwarded = len(seen)
                huge = b"x" * (MAX_REQUEST_BYTES + 1)
                for path in ("/admin/login", "/agent/chat", "/v1/chat/completions"):
                    resp = await client.post(
                        path, content=huge, headers={"Authorization": f"Bearer {TEST_KEY}"}
                    )
                    assert resp.status_code == 413, path
                assert len(seen) == forwarded


@pytest.mark.asyncio
async def test_home_page_opens_without_login_and_links_to_the_main_pages() -> None:
    app = create_app(
        settings=Settings(), db_pool=FakeAuthDB(), redis_client=FakeRedis(), providers={}
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://public.gateway"
    ) as client:
        resp = await client.get("/")
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/html")
        for link in ('href="/agent"', 'href="/admin"', 'href="/healthz"'):
            assert link in resp.text
        assert (await client.head("/")).status_code == 200
