"""Unit tests for configuration, models.yaml, DB/Redis helpers, base helpers, and SQL migrations."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from gateway.providers.base import (
    classify_http_status,
    create_provider_http_client,
    parse_retry_after,
    safe_error_snippet,
)
from migrations.runner import discover_migrations, run_migrations
from shared.config import Settings
from shared.db import check_db_health, create_db_pool
from shared.models import load_model_registry
from shared.redis import check_redis_health, create_redis_client
from shared.schemas import default_error_type

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_settings_masks_secrets_and_normalizes_empty_strings() -> None:
    settings = Settings(
        database_url="postgresql://user:db_secret_123@host/db",
        redis_url="redis://:redis_secret_456@host:6379/0",
        gemini_api_key="gem_secret_789",
        groq_api_key="   ",
        anthropic_api_key="",
        db_statement_cache_size="",
    )
    rendered = repr(settings)
    assert "db_secret_123" not in rendered
    assert "redis_secret_456" not in rendered
    assert "gem_secret_789" not in rendered
    assert settings.groq_api_key is None
    assert settings.anthropic_api_key is None
    assert settings.db_statement_cache_size is None
    assert settings.configured_providers() == ["gemini"]
    assert settings.provider_api_key("gemini") == "gem_secret_789"
    assert settings.provider_api_key("groq") is None


def test_neon_pooler_disables_statement_cache_automatically() -> None:
    direct = Settings(database_url="postgresql://u:p@ep-cool-123.us-east-2.aws.neon.tech/neondb")
    pooled = Settings(
        database_url="postgresql://u:p@ep-cool-123-pooler.us-east-2.aws.neon.tech/neondb"
    )
    explicit = Settings(
        database_url="postgresql://u:p@ep-cool-123.us-east-2.aws.neon.tech/neondb",
        db_statement_cache_size=0,
    )

    assert direct.effective_statement_cache_size() is None
    assert pooled.effective_statement_cache_size() == 0
    assert explicit.effective_statement_cache_size() == 0


def test_models_yaml_and_registry_selection() -> None:
    models_path = REPO_ROOT / "shared" / "models.yaml"
    data = yaml.safe_load(models_path.read_text(encoding="utf-8"))

    model_ids = {m["id"] for m in data["models"]}
    assert model_ids == {
        "gemini-3.5-flash-lite",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "claude-haiku-5-5",
        "claude-sonnet-5-6",
        "openrouter/free",
    }
    assert data["embeddings"]["model"] == "gemini-embedding-2"
    assert data["embeddings"]["dimensions"] == 768
    assert data["embeddings"]["query_prefix"] == "task: sentence similarity | query: "

    registry = load_model_registry(models_path)
    assert registry.embeddings is not None
    assert registry.embeddings.model == "gemini-embedding-2"
    assert registry.embeddings.dimensions == 768
    assert registry.get_provider("gemini") is not None
    assert registry.get_provider("unknown") is None
    assert registry.cheapest_for_providers(set()) is None
    cheapest_all = registry.cheapest_for_providers({"gemini", "groq", "anthropic"})
    assert cheapest_all is not None and cheapest_all.id == "claude-haiku-5-5"
    cheapest_two = registry.cheapest_for_providers({"gemini", "groq"})
    assert cheapest_two is not None and cheapest_two.id == "openai/gpt-oss-20b"


def test_initial_migration_contains_all_required_tables_and_indexes() -> None:
    migrations = discover_migrations()
    assert [m.name for m in migrations] == [
        "001_initial_schema.sql",
        "002_semantic_cache.sql",
        "003_prompts_and_evals.sql",
    ]

    sql = migrations[0].read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql

    sql_002 = migrations[1].read_text(encoding="utf-8")
    assert "SET DEFAULT 0.90" in sql_002
    assert "WHERE cache_threshold = 0.95" in sql_002
    assert "idx_cache_entries_dedup" in sql_002
    assert "idx_cache_entries_team_scope_expires" in sql_002
    assert "idx_cache_entries_team_expires" in sql_002

    required_tables = [
        "teams",
        "routes",
        "api_keys",
        "prompts",
        "prompt_versions",
        "datasets",
        "dataset_items",
        "eval_runs",
        "eval_results",
        "cache_entries",
        "traces",
        "orders",
        "refunds",
    ]
    for table in required_tables:
        assert f"CREATE TABLE IF NOT EXISTS {table}" in sql

    assert "embedding vector(768)" in sql
    assert "idx_cache_entries_team_scope" in sql
    assert "idx_traces_ts" in sql
    assert "idx_traces_team_ts" in sql
    assert "idx_traces_trace_group" in sql


@pytest.mark.asyncio
async def test_run_migrations_is_idempotent_and_sets_pooler_cache_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connect_calls: list[dict[str, Any]] = []
    applied_store: set[str] = set()
    executed_sql: list[str] = []
    closed = False

    class FakeMigConn:
        @asynccontextmanager
        async def transaction(self):
            yield

        async def execute(self, sql: str, *args: Any) -> str:
            executed_sql.append(sql)
            if "INSERT INTO schema_migrations" in sql:
                applied_store.add(args[0])
            return "OK"

        async def fetch(self, _sql: str) -> list[dict[str, str]]:
            return [{"filename": name} for name in applied_store]

        async def close(self) -> None:
            nonlocal closed
            closed = True

    async def fake_connect(**kwargs: Any) -> FakeMigConn:
        connect_calls.append(kwargs)
        return FakeMigConn()

    monkeypatch.setattr("migrations.runner.asyncpg.connect", fake_connect)
    settings = Settings(database_url="postgresql://u:p@ep-test-pooler.aws.neon.tech/db")

    first = await run_migrations(settings)
    assert first == [
        "001_initial_schema.sql",
        "002_semantic_cache.sql",
        "003_prompts_and_evals.sql",
    ]
    assert connect_calls[0]["statement_cache_size"] == 0
    assert closed is True

    # Second run skips already-applied migration
    second = await run_migrations(settings)
    assert second == []


@pytest.mark.asyncio
async def test_db_and_redis_pool_creation_and_timeout_health_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_pool_kwargs: dict[str, Any] = {}

    async def fake_create_pool(**kwargs: Any) -> object:
        captured_pool_kwargs.update(kwargs)
        return object()

    monkeypatch.setattr("shared.db.asyncpg.create_pool", fake_create_pool)
    settings = Settings(database_url="postgresql://u:p@ep-x-pooler.aws.neon.tech/db")
    await create_db_pool(settings)
    assert captured_pool_kwargs["min_size"] == 0
    assert captured_pool_kwargs["max_inactive_connection_lifetime"] == 60.0
    assert captured_pool_kwargs["statement_cache_size"] == 0

    # None pool / client
    assert await check_db_health(None) == (False, "pool not initialized")
    assert await check_redis_health(None) == (False, "client not initialized")

    # Timeout & unexpected result paths
    class SlowPool:
        @asynccontextmanager
        async def acquire(self):
            await asyncio.sleep(0.05)
            yield None

    assert await check_db_health(SlowPool(), timeout_s=0.01) == (False, "timeout")

    class WeirdPool:
        @asynccontextmanager
        async def acquire(self):
            class _C:
                async def fetchval(self, _q: str) -> int:
                    return 99

            yield _C()

    assert await check_db_health(WeirdPool()) == (False, "unexpected query result")

    class SlowRedis:
        async def ping(self) -> bool:
            await asyncio.sleep(0.05)
            return True

    assert await check_redis_health(SlowRedis(), timeout_s=0.01) == (False, "timeout")

    class FalseRedis:
        async def ping(self) -> bool:
            return False

    assert await check_redis_health(FalseRedis()) == (False, "unexpected ping response")

    redis_client = create_redis_client(Settings(redis_url="redis://localhost:6379/0"))
    await redis_client.aclose()


@pytest.mark.asyncio
async def test_provider_base_helpers_and_http_client_limits() -> None:
    assert parse_retry_after(httpx.Headers({"Retry-After": "1.5"})) == 1.5
    assert parse_retry_after(httpx.Headers({"Retry-After": "not-a-number"})) is None
    assert parse_retry_after(httpx.Headers({})) is None

    assert classify_http_status(429) == "rate_limit"
    assert classify_http_status(401) == "auth"
    assert classify_http_status(403) == "auth"
    assert classify_http_status(500) == "server_error"
    assert classify_http_status(529) == "server_error"
    assert classify_http_status(400) == "bad_request"

    assert default_error_type(429) == "rate_limit_error"
    assert default_error_type(401) == "authentication_error"
    assert default_error_type(503) == "server_error"
    assert default_error_type(400) == "invalid_request_error"

    r_str_err = httpx.Response(400, json={"error": "bad input sk_123"})
    assert safe_error_snippet(r_str_err, "sk_123") == "bad input [REDACTED]"

    r_msg = httpx.Response(400, json={"message": "x" * 250})
    snippet = safe_error_snippet(r_msg)
    assert len(snippet) == 200 and snippet.endswith("...")

    r_plain = httpx.Response(502, text="Bad Gateway")
    assert safe_error_snippet(r_plain) == "Bad Gateway"

    client = create_provider_http_client()
    await client.aclose()


def test_free_tier_only_is_the_default_and_drops_paid_keys() -> None:
    keys = {"gemini_api_key": "g", "groq_api_key": "q", "anthropic_api_key": "a"}

    free = Settings(**keys)
    assert free.configured_providers() == ["gemini", "groq"]
    assert free.provider_api_key("anthropic") is None

    paid_allowed = Settings(**keys, free_tier_only=False)
    assert paid_allowed.configured_providers() == ["gemini", "groq", "anthropic"]
