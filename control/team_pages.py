"""Admin pages for teams: limits, blocked topics, cache, routing policy and API keys.

The judge login is public, so it may only change teams it created, with small limits.
"""

from __future__ import annotations

import secrets
from decimal import Decimal
from typing import Annotated, Any

import asyncpg
from fastapi import APIRouter, Depends, Request, Response

from control.auth import AdminSession
from control.pages import (
    MICRO_INR_PER_INR,
    Form,
    PageError,
    go_to,
    page_connection,
    render,
    signed_form,
    signed_in,
    try_redis,
    valid_id,
)
from shared.models import get_model_registry
from shared.security import hash_api_key

router = APIRouter(prefix="/admin/teams", tags=["admin"])

Session = Annotated[AdminSession, Depends(signed_in)]
SignedForm = Annotated[tuple[AdminSession, Form], Depends(signed_form)]

POLICIES = ("cheapest", "fastest", "best")
MAX_BUDGET_INR = {"admin": 1_000_000, "judge": 50}
MAX_RPM = {"admin": 10_000, "judge": 60}
MAX_JUDGE_TEAMS = 20
MAX_KEYS_PER_TEAM = 20
MAX_TOPICS = 20

LIST_SQL = """
SELECT t.id, t.name, t.budget_micro_inr, t.is_eval, t.created_by,
       (SELECT COUNT(*) FROM api_keys k WHERE k.team_id = t.id AND k.revoked_at IS NULL) AS keys,
       COALESCE((
           SELECT SUM(tr.cost_micro_inr) FROM traces tr
           WHERE tr.team_id = t.id
             AND tr.ts >= date_trunc('month', NOW() AT TIME ZONE 'Asia/Kolkata')
                          AT TIME ZONE 'Asia/Kolkata'
       ), 0)::bigint AS spent_micro_inr
FROM teams t
ORDER BY t.is_eval, t.id DESC
LIMIT 200
"""


def can_edit(session: AdminSession, team: Any) -> bool:
    """Return True if this login may change the team."""
    return session.role == "admin" or team["created_by"] == session.role


@router.get("")
async def list_teams(request: Request, session: Session) -> Response:
    """Show every team with its budget and this month's spending."""
    async with page_connection(request) as conn:
        teams = await conn.fetch(LIST_SQL)
    return render(
        request,
        "teams.html",
        session,
        active_nav="teams",
        teams=teams,
        max_budget=MAX_BUDGET_INR[session.role],
    )


@router.post("")
async def create_team(request: Request, signed: SignedForm) -> Response:
    """Create a team with a default route. Its first key is created on the next page."""
    session, form = signed
    name = form.text("name", label="Name", max_chars=80)
    budget = form.rupees("budget_inr", label="Budget", high=MAX_BUDGET_INR[session.role])
    try:
        async with page_connection(request) as conn, conn.transaction():
            if session.role == "judge":
                count = await conn.fetchval("SELECT COUNT(*) FROM teams WHERE created_by = 'judge'")
                if count >= MAX_JUDGE_TEAMS:
                    raise PageError(f"This login can create up to {MAX_JUDGE_TEAMS} teams.")
            team_id = await conn.fetchval(
                """
                INSERT INTO teams (name, budget_micro_inr, created_by) VALUES ($1, $2, $3)
                RETURNING id
                """,
                name,
                budget,
                session.role,
            )
            await conn.execute(
                """
                WITH route AS (
                    INSERT INTO routes (team_id, name, policy) VALUES ($1, 'default', 'cheapest')
                    RETURNING id
                )
                UPDATE teams SET default_route_id = (SELECT id FROM route) WHERE id = $1
                """,
                team_id,
            )
    except asyncpg.UniqueViolationError as exc:
        raise PageError(f"A team called {name} already exists.") from exc
    return go_to(f"/admin/teams/{team_id}")


@router.get("/{team_id}")
async def show_team(request: Request, team_id: int, session: Session) -> Response:
    """Show a team's settings and keys."""
    return await _team_page(request, session, team_id)


@router.post("/{team_id}")
async def update_team(request: Request, team_id: int, signed: SignedForm) -> Response:
    """Save a team's limits, blocked topics, cache settings and routing policy."""
    session, form = signed
    budget = form.rupees("budget_inr", label="Budget", high=MAX_BUDGET_INR[session.role])
    token_budget = None
    if form.text("token_budget"):
        token_budget = form.whole_number(
            "token_budget", label="Token budget", low=0, high=1_000_000_000_000
        )
    topics = parse_topics(form.text("blocked_topics", max_chars=2_000))
    threshold = parse_threshold(form.text("cache_threshold", label="Cache threshold"))
    ttl_s = form.whole_number("cache_ttl_s", label="Cache lifetime", low=60, high=86_400)
    policy = form.text("policy", label="Policy")
    if policy not in POLICIES:
        raise PageError("Choose one of the listed policies.")
    models = form.values("allowed_models")
    if not set(models) <= {model.id for model in get_model_registry().models}:
        raise PageError("One of those models does not exist.")

    async with page_connection(request) as conn, conn.transaction():
        await _require_edit(conn, session, team_id)
        await conn.execute(
            """
            UPDATE teams
            SET budget_micro_inr = $2, token_budget = $3, blocked_topics = $4,
                cache_enabled = $5, cache_threshold = $6, cache_ttl_s = $7
            WHERE id = $1
            """,
            team_id,
            budget,
            token_budget,
            topics,
            form.text("cache_enabled") == "on",
            float(threshold),
            ttl_s,
        )
        await conn.execute(
            """
            UPDATE routes SET policy = $2, allowed_models = $3
            WHERE id = (SELECT default_route_id FROM teams WHERE id = $1)
            """,
            team_id,
            policy,
            models or None,
        )
        hashes = await conn.fetch("SELECT key_hash FROM api_keys WHERE team_id = $1", team_id)
    applied = await _forget_keys(request, [row["key_hash"] for row in hashes])
    return go_to(f"/admin/teams/{team_id}?saved={'now' if applied else 'soon'}")


@router.post("/{team_id}/keys")
async def create_key(request: Request, team_id: int, signed: SignedForm) -> Response:
    """Create a key and show it once. Only its hash is stored."""
    session, form = signed
    rpm = form.whole_number("rpm", label="Requests per minute", low=1, high=MAX_RPM[session.role])
    raw_key = f"tom_{secrets.token_urlsafe(24)}"
    async with page_connection(request) as conn, conn.transaction():
        await _require_edit(conn, session, team_id)
        active = await conn.fetchval(
            "SELECT COUNT(*) FROM api_keys WHERE team_id = $1 AND revoked_at IS NULL", team_id
        )
        if active >= MAX_KEYS_PER_TEAM:
            raise PageError(f"A team can have up to {MAX_KEYS_PER_TEAM} active keys.")
        await conn.execute(
            "INSERT INTO api_keys (team_id, key_hash, prefix, rpm) VALUES ($1, $2, $3, $4)",
            team_id,
            hash_api_key(raw_key),
            raw_key[:8],
            rpm,
        )
    # No redirect here: the key must not appear in an address or be stored anywhere.
    return await _team_page(request, session, team_id, new_key=raw_key)


@router.post("/{team_id}/keys/{key_id}/revoke")
async def revoke_key(request: Request, team_id: int, key_id: int, signed: SignedForm) -> Response:
    """Switch off a key. It stops working within a few seconds."""
    session, _ = signed
    async with page_connection(request) as conn, conn.transaction():
        await _require_edit(conn, session, team_id)
        key_hash = await conn.fetchval(
            """
            UPDATE api_keys SET revoked_at = COALESCE(revoked_at, NOW())
            WHERE id = $1 AND team_id = $2 RETURNING key_hash
            """,
            valid_id(key_id),
            team_id,
        )
    if key_hash is None:
        raise PageError("There is no such key.", status_code=404)
    applied = await _forget_keys(request, [key_hash])
    return go_to(f"/admin/teams/{team_id}?saved={'now' if applied else 'soon'}")


async def _team_page(
    request: Request, session: AdminSession, team_id: int, *, new_key: str | None = None
) -> Response:
    """Render one team, with its new key if one was just created."""
    async with page_connection(request) as conn:
        team = await conn.fetchrow(
            """
            SELECT t.*, r.policy, r.allowed_models
            FROM teams t LEFT JOIN routes r ON r.id = t.default_route_id
            WHERE t.id = $1
            """,
            valid_id(team_id),
        )
        if team is None:
            raise PageError("There is no such team.", status_code=404)
        keys = await conn.fetch(
            """
            SELECT id, prefix, rpm, created_at, revoked_at FROM api_keys
            WHERE team_id = $1 ORDER BY revoked_at IS NOT NULL, id DESC LIMIT 50
            """,
            team_id,
        )
    return render(
        request,
        "team_detail.html",
        session,
        active_nav="teams",
        team=team,
        keys=keys,
        budget_inr=f"{Decimal(team['budget_micro_inr']) / MICRO_INR_PER_INR:f}",
        policies=POLICIES,
        models=get_model_registry().models,
        editable=can_edit(session, team),
        max_budget=MAX_BUDGET_INR[session.role],
        max_rpm=MAX_RPM[session.role],
        new_key=new_key,
        saved=request.query_params.get("saved"),
    )


async def _require_edit(conn: Any, session: AdminSession, team_id: int) -> None:
    """Lock the team, and stop if it does not exist or this login may not change it."""
    team = await conn.fetchrow(
        "SELECT created_by FROM teams WHERE id = $1 FOR UPDATE", valid_id(team_id)
    )
    if team is None:
        raise PageError("There is no such team.", status_code=404)
    if not can_edit(session, team):
        raise PageError("This login can change only the teams it created.", status_code=403)


async def _forget_keys(request: Request, key_hashes: list[str]) -> bool:
    """Remove the gateway's saved copy of these keys, so changes apply quickly.

    Each gateway process also remembers a key for 5 seconds. If Redis is unavailable, the
    old settings can last up to 60 seconds, and the page says so.
    """
    if not key_hashes:
        return True
    names = [f"cfg:key:{key_hash}" for key_hash in key_hashes]
    return await try_redis(request, lambda redis: redis.delete(*names))


def parse_topics(text: str) -> list[str]:
    """Read blocked topics separated by commas or new lines."""
    topics = [part.strip() for part in text.replace("\n", ",").split(",") if part.strip()]
    if len(topics) > MAX_TOPICS or any(len(topic) > 60 for topic in topics):
        raise PageError(f"Use up to {MAX_TOPICS} topics of at most 60 characters each.")
    return list(dict.fromkeys(topics))


def parse_threshold(text: str) -> Decimal:
    """Read a cache similarity between 0.90 and 1. Lower values reused wrong answers."""
    try:
        value = Decimal(text)
    except ArithmeticError:
        value = Decimal("NaN")
    if not value.is_finite() or not Decimal("0.9") <= value <= 1:
        raise PageError("Cache threshold must be from 0.90 to 1.")
    return value
