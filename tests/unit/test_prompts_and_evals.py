"""Tests for saved prompts, eval runs and the admin pages around them. Fakes only."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from typing import Any

import fakeredis.aioredis as fakeredis_aio
import httpx
import pytest

from control.app import create_control_app
from control.eval_pages import best_version, parse_items, parse_versions
from control.pages import Form, PageError
from control.prompt_pages import diff_templates
from control.team_pages import can_edit, parse_threshold, parse_topics
from control.auth import AdminSession
from gateway.app import create_app
from gateway.providers.base import CompletionResult, ProviderAdapter, ProviderError, Usage
from shared.config import Settings
from shared.models import ModelConfig, get_model_registry
from shared.prompts import (
    MissingVariablesError,
    PromptVersion,
    extract_variables,
    live_prompt_key,
    render_template,
)
from shared.security import hash_api_key
from worker.evals import EvalConfigError, EvalWorker, normalize_label

TEST_KEY = "tom_prompt_test_key"
GEMINI = "gemini-3.5-flash-lite"
GROQ = "openai/gpt-oss-20b"


async def _no_sleep(_seconds: float) -> None:
    await asyncio.sleep(0)


class RecordingAdapter(ProviderAdapter):
    """Fake provider that remembers what it was sent."""

    def __init__(self, name: str, reply: str = "refund") -> None:
        self.provider_name = name
        self.reply = reply
        self.down = False
        self.requests: list[dict[str, Any]] = []

    async def complete(self, request: dict[str, Any], model: ModelConfig) -> CompletionResult:
        self.requests.append(request)
        if self.down:
            raise ProviderError(
                "rate_limit", provider=self.provider_name, status=429, message="limit"
            )
        message = {"role": "assistant", "content": self.reply}
        return CompletionResult(
            payload={
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
            },
            usage=Usage(100, 5, 105),
            provider=self.provider_name,
            model=model.id,
        )

    async def stream(self, request: dict[str, Any], model: ModelConfig):
        raise NotImplementedError
        yield


class FakePromptDB:
    """Fake Postgres holding one team key and the versions of one prompt."""

    def __init__(self, *, pin_model: bool = False, blocked_topics: list[str] | None = None) -> None:
        self.templates = {1: "Old: {{message}}", 2: "New: {{message}}"}
        self.live = 1
        self.key = {
            "key_id": 1, "team_id": 1, "rpm": 100, "revoked_at": None, "pin_model": pin_model,
            "team_name": "team", "budget_micro_inr": 50_000_000, "token_budget": None,
            "blocked_topics": blocked_topics or [], "cache_enabled": False,
            "cache_threshold": 0.9, "cache_ttl_s": 60, "default_route_id": None, "routes": [],
        }

    @asynccontextmanager
    async def acquire(self):
        db = self

        class _Conn:
            async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
                if "FROM api_keys k" in query:
                    return db.key if args[0] == hash_api_key(TEST_KEY) else None
                if "FROM prompts p" in query:
                    version = args[1] or db.live
                    if args[0] != "greet" or version not in db.templates:
                        return None
                    template = db.templates[version]
                    return {"name": "greet", "version": version, "template": template}
                return {"total_inr": 0, "total_tok": 0}

        yield _Conn()


@asynccontextmanager
async def _gateway(db: FakePromptDB, *adapters: RecordingAdapter):
    """Yield (function that sends a chat request, fake Redis)."""
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    app = create_app(
        settings=Settings(),
        db_pool=db,
        redis_client=redis,
        providers={adapter.provider_name: adapter for adapter in adapters},
        sleep_fn=_no_sleep,
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://gateway"
        ) as client,
    ):

        async def send(body: dict[str, Any]) -> httpx.Response:
            return await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json={"model": "auto", **body},
            )

        yield send, redis
    await redis.aclose()


def _prompt(**overrides: Any) -> dict[str, Any]:
    return {"prompt": {"name": "greet", "variables": {"message": "hi"}, **overrides}}


# --- Templates ---


def test_template_variables_are_filled_once_and_missing_ones_are_named() -> None:
    template = "{{ name }} said {{text}}, {{name}}! {not} {{ 1bad }}"
    assert extract_variables(template) == ["name", "text"]
    # A value that looks like a variable stays plain text.
    assert render_template(template, {"name": "Asha", "text": "{{name}}"}) == (
        "Asha said {{name}}, Asha! {not} {{ 1bad }}"
    )
    with pytest.raises(MissingVariablesError) as error:
        render_template(template, {"text": "x"})
    assert error.value.names == ["name"]


# --- Gateway ---


@pytest.mark.asyncio
async def test_promotion_changes_the_next_request_and_old_versions_stay_available() -> None:
    db, adapter = FakePromptDB(), RecordingAdapter("gemini")
    async with _gateway(db, adapter) as (send, redis):
        assert (await send(_prompt())).status_code == 200
        assert adapter.requests[-1]["messages"] == [{"role": "user", "content": "Old: hi"}]

        # What the promote page does: change the row, then replace the entry in Redis.
        db.live = 2
        promoted = PromptVersion("greet", 2, db.templates[2])
        await redis.set(live_prompt_key("greet"), promoted.to_json(), ex=60)
        await send({**_prompt(), "messages": [{"role": "user", "content": "question"}]})
        assert adapter.requests[-1]["messages"] == [
            {"role": "system", "content": "New: hi"},
            {"role": "user", "content": "question"},
        ]
        assert "prompt" not in adapter.requests[-1]

        await send(_prompt(version=1))
        assert adapter.requests[-1]["messages"][0]["content"] == "Old: hi"


@pytest.mark.asyncio
async def test_prompt_errors_use_the_documented_codes() -> None:
    adapter = RecordingAdapter("gemini")
    async with _gateway(FakePromptDB(), adapter) as (send, _redis):
        missing = await send(_prompt(variables={}))
        unknown = [await send(_prompt(name="nope")), await send(_prompt(version=9))]
        empty = await send({"messages": []})

    assert missing.status_code == 400
    assert missing.json()["error"]["code"] == "missing_prompt_variable"
    assert "message" in missing.json()["error"]["message"]
    for response in (*unknown, empty):
        assert response.status_code == 400
        assert response.json()["error"]["code"] == "invalid_request"
    assert empty.json()["error"]["param"] == "messages"
    assert adapter.requests == []


@pytest.mark.asyncio
async def test_variables_are_redacted_and_checked_for_blocked_topics() -> None:
    adapter = RecordingAdapter("gemini")
    async with _gateway(FakePromptDB(blocked_topics=["gambling"]), adapter) as (send, _redis):
        messages = [{"role": "user", "content": "hello"}]
        blocked = await send(
            {**_prompt(variables={"message": "best gambling sites"}), "messages": messages}
        )
    assert blocked.json()["error"]["code"] == "blocked_topic"

    async with _gateway(FakePromptDB(), adapter) as (send, _redis):
        await send(_prompt(variables={"message": "call 9876543210"}))
    assert adapter.requests[-1]["messages"][0]["content"] == "Old: call [PHONE]"


@pytest.mark.asyncio
async def test_pinned_key_never_falls_back() -> None:
    gemini, groq = RecordingAdapter("gemini"), RecordingAdapter("groq")
    gemini.down = True
    request = {"model": GEMINI, "messages": [{"role": "user", "content": "x"}]}

    async with _gateway(FakePromptDB(pin_model=True), gemini, groq) as (send, _redis):
        assert (await send(request)).status_code == 503
        assert groq.requests == []
        assert (await send({**request, "model": "auto"})).status_code == 400

    async with _gateway(FakePromptDB(), gemini, groq) as (send, _redis):
        assert (await send(request)).status_code == 200


# --- Eval runs ---


class FakeEvalDB:
    """Fake Postgres for one eval run."""

    def __init__(self, models: list[str]) -> None:
        self.run = {"status": "queued", "error": None}
        self.models = models
        self.items = [
            {"id": i, "input": json.dumps({"message": f"m{i}"}), "expected": "refund"}
            for i in (1, 2)
        ]
        self.results: dict[tuple[int, int, str], bool] = {}
        self.revoked = 0

    @asynccontextmanager
    async def acquire(self):
        db = self

        class _Conn:
            @asynccontextmanager
            async def transaction(self):
                yield

            async def fetchrow(self, _query: str, *_args: Any) -> dict[str, Any] | None:
                if db.run["status"] not in ("queued", "running"):
                    return None
                db.run["status"] = "running"
                return {"versions": [1, 2], "models": db.models, "dataset_id": 1, "name": "p"}

            async def fetch(self, query: str, *_args: Any) -> list[dict[str, Any]]:
                if "FROM dataset_items" in query:
                    return db.items
                return [
                    {"item_id": item, "version": version, "model": model}
                    for item, version, model in db.results
                ]

            async def fetchval(self, query: str, *_args: Any) -> Any:
                if "COUNT(*) FROM eval_results" in query:
                    return len(db.results)
                return db.run["status"] if "SELECT status" in query else 1

            async def execute(self, query: str, *args: Any) -> None:
                if "INSERT INTO eval_results" in query:
                    db.results.setdefault((args[1], args[2], args[3]), args[5])
                elif "UPDATE eval_runs" in query and db.run["status"] == "running":
                    db.run = {"status": args[1], "error": args[2]}
                elif "SET revoked_at" in query:
                    db.revoked += 1

        yield _Conn()


def _eval_worker(db: FakeEvalDB, handler: Any) -> EvalWorker:
    return EvalWorker(
        redis_client=fakeredis_aio.FakeRedis(decode_responses=True),
        db_pool=db,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        gateway_url="http://gateway",
        registry=get_model_registry(),
        usd_inr=90,
        sleep_fn=_no_sleep,
    )


def _answer(request: httpx.Request, text: str, model: str | None = None) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(
        200,
        headers={"X-Tomato-Model": model or body["model"]},
        json={
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 5},
        },
    )


@pytest.mark.asyncio
async def test_run_keeps_missing_answers_apart_from_wrong_ones_and_resumes() -> None:
    db = FakeEvalDB([GEMINI, GROQ])
    groq_is_down = True
    sent: list[dict[str, Any]] = []

    def gateway(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sent.append(body)
        if groq_is_down and body["model"] == GROQ:
            return httpx.Response(503, json={"error": {"code": "all_providers_failed"}})
        return _answer(request, "Refund." if body["prompt"]["version"] == 2 else "I think refund")

    worker = _eval_worker(db, gateway)
    await worker.process_run(7, stop_event=asyncio.Event())
    assert db.run == {"status": "partial", "error": "4 of 8 answers are missing."}
    assert db.results == {
        (item, version, GEMINI): version == 2 for item in (1, 2) for version in (1, 2)
    }

    groq_is_down = False
    sent.clear()
    db.run["status"] = "queued"
    await worker.process_run(7, stop_event=asyncio.Event())
    assert db.run["status"] == "completed"
    assert len(db.results) == 8
    assert {body["model"] for body in sent} == {GROQ}, "saved answers must not be asked again"
    assert db.revoked == 2


@pytest.mark.asyncio
async def test_answer_from_another_model_is_never_saved() -> None:
    db = FakeEvalDB([GEMINI])
    worker = _eval_worker(db, lambda request: _answer(request, "refund", model=GROQ))
    with pytest.raises(EvalConfigError):
        await worker.process_run(7, stop_event=asyncio.Event())
    assert db.results == {}
    assert db.revoked == 1


@pytest.mark.asyncio
async def test_cancelled_run_stops_before_the_next_question() -> None:
    db = FakeEvalDB([GEMINI])

    def gateway(request: httpx.Request) -> httpx.Response:
        db.run["status"] = "cancelled"
        return _answer(request, "refund")

    await _eval_worker(db, gateway).process_run(7, stop_event=asyncio.Event())
    assert len(db.results) == 1
    assert db.run["status"] == "cancelled"


def test_labels_match_exactly_except_for_punctuation_and_case() -> None:
    assert normalize_label(' "Refund."\n') == normalize_label("**refund**") == "refund"
    assert normalize_label("I would refund") != "refund"


def test_best_version_ignores_incomplete_results_and_prefers_the_cheaper_one() -> None:
    def row(version: int, answered: int, accuracy: float, cost: int) -> dict[str, Any]:
        return {
            "version": version, "answered": answered, "accuracy": accuracy, "cost_micro_inr": cost
        }

    report = [row(1, 20, 0.9, 50), row(2, 20, 0.9, 40), row(3, 5, 1.0, 1)]
    best = best_version(report, 20)
    assert best is not None and best["version"] == 2
    assert best_version([], 20) is None


# --- Admin pages ---


def test_form_values_are_checked() -> None:
    form = Form({"a": ["1.5"], "bad": ["NaN"], "neg": ["-1"], "n": ["7"], "nul": ["\x00"]})
    assert form.rupees("a", label="A", high=50) == 1_500_000
    assert form.whole_number("n", label="N", low=1, high=9) == 7
    for call in (
        lambda: form.rupees("bad", label="B", high=50),
        lambda: form.rupees("neg", label="B", high=50),
        lambda: form.whole_number("n", label="N", low=8, high=9),
        lambda: form.text("nul"),
        lambda: form.text("absent", label="Name"),
        lambda: parse_versions("1; 2"),
        lambda: parse_threshold("0.5"),
        lambda: parse_topics(",".join(f"t{i}" for i in range(21))),
    ):
        with pytest.raises(PageError):
            call()
    assert parse_versions("2, 1, 2") == [1, 2]
    assert parse_topics("a, b\nc,,a") == ["a", "b", "c"]


def test_dataset_lines_are_checked_and_the_bad_line_is_named() -> None:
    good = '{"input": {"message": "hi"}, "expected": " other "}'
    assert parse_items(f"{good}\n\n") == [({"message": "hi"}, "other")]
    for bad in ("nope", "[1]", '{"input": {}, "expected": "x"}', '{"input": {"m": 1}, "expected": "x"}'):
        with pytest.raises(PageError, match="Line 2"):
            parse_items(f"{good}\n{bad}")
    with pytest.raises(PageError):
        parse_items("")


def test_diff_marks_added_and_removed_lines() -> None:
    assert diff_templates("a\nb", "a\nc") == [("same", "a"), ("removed", "b"), ("added", "c")]


def test_judge_can_edit_only_teams_it_created() -> None:
    admin, judge = (AdminSession(role=role, exp=0, sid="s") for role in ("admin", "judge"))
    assert can_edit(admin, {"created_by": "judge"})
    assert can_edit(judge, {"created_by": "judge"})
    assert not can_edit(judge, {"created_by": "admin"})
    assert not can_edit(judge, {"created_by": "system"})


@pytest.mark.asyncio
async def test_every_new_page_needs_a_login_and_every_form_needs_its_token() -> None:
    settings = Settings(admin_password="pw", session_secret="test-secret-for-signing-only")
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    app = create_control_app(settings, db_pool=FakePromptDB(), redis_client=redis)
    page_routes = [
        (re.sub(r"\{[^}]+\}", "1", route.path), method)
        for router in _page_routers()
        for route in router.routes
        for method in route.methods
    ]
    assert len(page_routes) >= 18
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://c") as client,
    ):
        for path, method in page_routes:
            response = await client.request(method, path)
            assert 'name="password"' in response.text, f"{method} {path} is open"

        login = await client.get("/admin")
        token = re.search(r'csrf_token"\s+value="([^"]*)"', login.text)
        assert token is not None
        await client.post(
            "/admin/login", data={"role": "admin", "password": "pw", "csrf_token": token[1]}
        )
        for path, method in page_routes:
            if method == "POST":
                assert (await client.post(path, data={})).status_code == 403, path
    await redis.aclose()


def _page_routers() -> list[Any]:
    from control import eval_pages, prompt_pages, team_pages

    return [eval_pages.router, prompt_pages.router, team_pages.router]
