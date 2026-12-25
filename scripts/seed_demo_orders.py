"""Seed or reset the four synthetic demo orders used by the refund assistant.

Safe to run repeatedly:
- Default mode inserts any missing demo orders (``ON CONFLICT DO NOTHING``).
- ``--reset`` restores ``TOM-1001``..``TOM-1004`` and their refund records back to fresh
  timestamps relative to ``NOW()``, because the 24-hour refund rule expires older orders.

Usage:
    uv run python scripts/seed_demo_orders.py
    uv run python scripts/seed_demo_orders.py --reset
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.demo import DEMO_ORDER_CODES, seed_demo_orders
from shared.config import Settings, get_settings
from shared.db import create_db_pool


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI flags for seeding or resetting demo orders."""
    parser = argparse.ArgumentParser(
        description="Add or reset made-up demo orders (TOM-1001 through TOM-1004)."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset all four demo orders and their refund state to fresh timestamps.",
    )
    return parser


async def _run_cli(reset: bool, settings: Settings | None = None) -> int:
    """Seed or reset demo orders against the configured database."""
    cfg = settings or get_settings()
    pool = await create_db_pool(cfg)
    try:
        touched = await seed_demo_orders(pool, reset=reset)
    finally:
        await pool.close()

    if reset:
        print(f"Reset demo orders: {', '.join(touched)}")
    elif touched:
        print(f"Inserted demo orders: {', '.join(touched)}")
    else:
        print(
            f"All demo orders already exist ({', '.join(DEMO_ORDER_CODES)}). "
            "Pass --reset to refresh their timestamps and statuses."
        )
    return 0


def main() -> None:
    """Entry point for CLI execution."""
    args = build_arg_parser().parse_args()
    raise SystemExit(asyncio.run(_run_cli(reset=bool(args.reset))))


if __name__ == "__main__":
    main()
