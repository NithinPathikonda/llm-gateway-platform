"""Plain SQL migration runner using asyncpg.

Usage:
    uv run python -m migrations.runner
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import asyncpg

from shared.config import Settings, get_settings

MIGRATIONS_DIR = Path(__file__).resolve().parent


def discover_migrations(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    """Return sorted .sql migration files."""
    return sorted(directory.glob("*.sql"))


async def run_migrations(settings: Settings | None = None) -> list[str]:
    """Apply all unapplied .sql migrations in order and return newly applied filenames."""
    cfg = settings or get_settings()
    connect_kwargs: dict[str, Any] = {
        "dsn": cfg.database_url.get_secret_value(),
        "timeout": 10.0,
    }
    cache_size = cfg.effective_statement_cache_size()
    if cache_size is not None:
        connect_kwargs["statement_cache_size"] = cache_size

    conn = await asyncpg.connect(**connect_kwargs)
    applied_now: list[str] = []
    try:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                filename TEXT PRIMARY KEY,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
        rows = await conn.fetch("SELECT filename FROM schema_migrations")
        already_applied = {row["filename"] for row in rows}

        for sql_path in discover_migrations():
            if sql_path.name in already_applied:
                continue
            sql = sql_path.read_text(encoding="utf-8")
            async with conn.transaction():
                await conn.execute(sql)
                await conn.execute(
                    "INSERT INTO schema_migrations (filename) VALUES ($1)",
                    sql_path.name,
                )
            applied_now.append(sql_path.name)
    finally:
        await conn.close()

    return applied_now


def main() -> None:
    applied = asyncio.run(run_migrations())
    if applied:
        print(f"Applied migrations: {', '.join(applied)}")
    else:
        print("Database is up to date (no new migrations).")


if __name__ == "__main__":
    main()
