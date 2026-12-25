"""Provision the refund agent's dedicated team, default route, and hashed API key.

Only the SHA-256 hash and short prefix of the API key are stored in Postgres. To prevent
accidental secret exposure in logs, a new raw API key is minted and printed to stdout once
only when ``--print-key`` is explicitly passed.

Usage:
    uv run python scripts/create_agent_key.py --print-key
"""

from __future__ import annotations

import argparse
import asyncio
import secrets
import sys
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python scripts/create_agent_key.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.money import parse_amount_inr_to_micro
from shared.config import Settings, get_settings
from shared.db import create_db_pool, db_connection
from shared.security import hash_api_key

DEFAULT_TEAM_NAME = "refund-agent"
DEFAULT_BUDGET_INR = "50.00"
DEFAULT_RPM = 60
SCRIPT_DB_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class ProvisionResult:
    """Outcome of provisioning the refund agent's team and optional API key."""

    team_id: int
    team_name: str
    active_key_count: int
    raw_key: str | None
    key_prefix: str | None


async def provision_agent_team_and_key(
    conn: Any,
    *,
    team_name: str = DEFAULT_TEAM_NAME,
    budget_inr: str | Decimal = DEFAULT_BUDGET_INR,
    rpm: int = DEFAULT_RPM,
    mint_key: bool = False,
    revoke_existing: bool = False,
) -> ProvisionResult:
    """Ensure ``team_name`` and its default route exist; mint a hashed key when requested.

    Runs inside a single transaction so partial failures never leave a team without a
    default route or store an unlinked key.
    """
    budget_micro_inr = parse_amount_inr_to_micro(budget_inr)
    if budget_micro_inr <= 0:
        raise ValueError("budget_inr must be positive.")
    if rpm < 1:
        raise ValueError("rpm must be at least 1.")

    raw_key: str | None = None
    key_prefix: str | None = None

    async with conn.transaction():
        team_id = await conn.fetchval(
            """
            INSERT INTO teams (name, budget_micro_inr, is_eval)
            VALUES ($1, $2, FALSE)
            ON CONFLICT (name) DO UPDATE
            SET budget_micro_inr = EXCLUDED.budget_micro_inr
            RETURNING id
            """,
            team_name,
            budget_micro_inr,
        )
        route_id = await conn.fetchval(
            """
            INSERT INTO routes (team_id, name, policy)
            VALUES ($1, 'default', 'cheapest')
            ON CONFLICT (team_id, name) DO UPDATE
            SET policy = EXCLUDED.policy
            RETURNING id
            """,
            team_id,
        )
        await conn.execute(
            "UPDATE teams SET default_route_id = COALESCE(default_route_id, $1) WHERE id = $2",
            route_id,
            team_id,
        )

        if mint_key:
            if revoke_existing:
                await conn.execute(
                    """
                    UPDATE api_keys
                    SET revoked_at = NOW()
                    WHERE team_id = $1 AND revoked_at IS NULL
                    """,
                    team_id,
                )
            raw_key = f"tom_agent_{secrets.token_urlsafe(24)}"
            key_hash = hash_api_key(raw_key)
            key_prefix = raw_key[:14]
            await conn.execute(
                """
                INSERT INTO api_keys (team_id, key_hash, prefix, rpm)
                VALUES ($1, $2, $3, $4)
                """,
                team_id,
                key_hash,
                key_prefix,
                rpm,
            )

        active_count = await conn.fetchval(
            "SELECT COUNT(*) FROM api_keys WHERE team_id = $1 AND revoked_at IS NULL",
            team_id,
        )

    return ProvisionResult(
        team_id=int(team_id),
        team_name=team_name,
        active_key_count=int(active_count or 0),
        raw_key=raw_key,
        key_prefix=key_prefix,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the command-line parser for provisioning the refund agent key."""
    parser = argparse.ArgumentParser(
        description=(
            "Create or update the refund agent's team and hashed API key. "
            "Pass --print-key to mint a new key and print it once."
        )
    )
    parser.add_argument(
        "--team-name",
        default=DEFAULT_TEAM_NAME,
        help=f"Team name in Postgres (default: {DEFAULT_TEAM_NAME}).",
    )
    parser.add_argument(
        "--budget-inr",
        default=DEFAULT_BUDGET_INR,
        help=f"Monthly budget in INR (default: {DEFAULT_BUDGET_INR}).",
    )
    parser.add_argument(
        "--rpm",
        type=int,
        default=DEFAULT_RPM,
        help=f"Requests-per-minute limit for the minted key (default: {DEFAULT_RPM}).",
    )
    parser.add_argument(
        "--print-key",
        action="store_true",
        help="Mint a new API key, store only its SHA-256 hash, and print the key once.",
    )
    parser.add_argument(
        "--revoke-existing",
        action="store_true",
        help="Revoke earlier active keys on this team when minting a new key.",
    )
    return parser


async def _run_cli(args: argparse.Namespace, settings: Settings | None = None) -> int:
    """Connect to Postgres, provision the team/key, and print only what was requested."""
    cfg = settings or get_settings()
    pool = await create_db_pool(cfg)
    try:
        async with db_connection(pool, SCRIPT_DB_TIMEOUT_S) as conn:
            result = await provision_agent_team_and_key(
                conn,
                team_name=args.team_name,
                budget_inr=args.budget_inr,
                rpm=args.rpm,
                mint_key=bool(args.print_key),
                revoke_existing=bool(args.revoke_existing),
            )
    finally:
        await pool.close()

    if args.print_key and result.raw_key is not None:
        print(
            f"Created API key for team '{result.team_name}' (#{result.team_id}, "
            f"prefix {result.key_prefix}). Save it now; only its hash is stored:"
        )
        print(f"AGENT_API_KEY={result.raw_key}")
    else:
        print(
            f"Team '{result.team_name}' (#{result.team_id}) is ready "
            f"({result.active_key_count} active key(s)). "
            "No key was printed; rerun with --print-key to mint and display a key once."
        )
    return 0


def main() -> None:
    """Entry point for CLI execution."""
    parser = build_arg_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run_cli(args)))


if __name__ == "__main__":
    main()
