"""Unit tests for configuration, models.yaml, and SQL migration files."""

from __future__ import annotations

from pathlib import Path

import yaml

from migrations.runner import discover_migrations
from shared.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_settings_masks_secrets_in_repr() -> None:
    settings = Settings(
        database_url="postgresql://user:db_secret_123@host/db",
        redis_url="redis://:redis_secret_456@host:6379/0",
        gemini_api_key="gem_secret_789",
    )
    rendered = repr(settings)
    assert "db_secret_123" not in rendered
    assert "redis_secret_456" not in rendered
    assert "gem_secret_789" not in rendered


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


def test_models_yaml_has_expected_models_and_embeddings() -> None:
    models_path = REPO_ROOT / "shared" / "models.yaml"
    data = yaml.safe_load(models_path.read_text(encoding="utf-8"))

    model_ids = {m["id"] for m in data["models"]}
    assert model_ids == {
        "gemini-2.5-flash-lite",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "claude-haiku-5-5",
        "claude-sonnet-5-6",
        "openrouter/free",
    }
    assert data["embeddings"]["model"] == "gemini-embedding-001"
    assert data["embeddings"]["dimensions"] == 768


def test_initial_migration_contains_all_required_tables_and_indexes() -> None:
    migrations = discover_migrations()
    assert [m.name for m in migrations] == ["001_initial_schema.sql"]

    sql = migrations[0].read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql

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
