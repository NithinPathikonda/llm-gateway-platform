"""Applies the numbered .sql files in this folder to Postgres, in order.

Applied files are recorded in the ``schema_migrations`` table, so running this again
is safe. Never edit a file that has been applied; add the next number instead.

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
    """Return the .sql files sorted by name, so 001 runs before 002."""
    return sorted(directory.glob("*.sql"))


async def run_migrations(settings: Settings | None = None) -> list[str]:
    """Apply every migration that has not run yet and return their filenames.

    Each file and its record are saved in one transaction. If a file fails, its changes
    are undone, the error is raised and later files do not run.
    """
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
    """Run the migrations from the command line and print what was applied."""
    applied = asyncio.run(run_migrations())
    if applied:
        print(f"Applied migrations: {', '.join(applied)}")
    else:
        print("Database is up to date (no new migrations).")


if __name__ == "__main__":
    main()
