"""Endpoints that let an automated test suite set itself up.

    POST /api/eval/team       Creates a team and returns a working API key.
    GET  /api/eval/providers  Lists the providers that have a key configured.

They need no login, so they return 404 unless EVAL_HOOKS_ENABLED=true.
"""

from __future__ import annotations

import json
import logging
import math
import secrets
import uuid

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from shared.db import db_connection
from shared.schemas import APIError, EvalTeamRequest
from shared.security import hash_api_key

logger = logging.getLogger(__name__)

MICRO_INR_PER_INR = 1_000_000
MAX_PG_INT32 = 2_147_483_647
MAX_BUDGET_INR = 9_000_000_000_000.0  # Keeps budget_micro_inr safely within Postgres BIGINT.
EVAL_TEAM_DB_TIMEOUT_S = 5.0

router = APIRouter(prefix="/api/eval", tags=["eval"])


def _require_eval_hooks_enabled(request: Request) -> None:
    """Raise a 404 if the hooks are switched off, as if the route did not exist."""
    if not request.app.state.settings.eval_hooks_enabled:
        raise APIError(404, "not_found", "Eval hooks are disabled.")


def _reject_non_finite_json(constant: str) -> None:
    """Refuse NaN and Infinity, which Python's JSON parser accepts by default."""
    raise ValueError(f"Non-finite JSON constant not allowed: {constant}")


async def _parse_eval_team_body(request: Request) -> EvalTeamRequest:
    """Read the optional JSON body and return validated settings.

    A missing body, an empty body and null fields all fall back to the defaults. The
    body is parsed by hand because every one of those cases must be accepted.

    Raises:
        APIError: 400 ``invalid_request`` for invalid JSON, wrong types, or numbers too
            large for their database columns.
    """
    raw = await request.body()
    if not raw or not raw.strip():
        return EvalTeamRequest()

    try:
        parsed = json.loads(raw, parse_constant=_reject_non_finite_json)
    except ValueError as exc:
        raise APIError(400, "invalid_request", "Request body must be valid JSON.") from exc

    if parsed is None:
        return EvalTeamRequest()
    if not isinstance(parsed, dict):
        raise APIError(400, "invalid_request", "Request body must be a JSON object.")

    # Treat explicit null fields as omitted so defaults apply.
    cleaned = {k: v for k, v in parsed.items() if v is not None}

    try:
        payload = EvalTeamRequest.model_validate(cleaned)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else {}
        loc = first.get("loc") or ()
        param = ".".join(str(p) for p in loc) or None
        msg = str(first.get("msg") or "Invalid eval team payload.")
        raise APIError(400, "invalid_request", msg, param=param) from exc

    if payload.rpm > MAX_PG_INT32:
        raise APIError(400, "invalid_request", "rpm exceeds maximum allowed value.", param="rpm")
    if not math.isfinite(payload.budget_inr) or payload.budget_inr > MAX_BUDGET_INR:
        raise APIError(
            400,
            "invalid_request",
            "budget_inr must be a finite number within allowed bounds.",
            param="budget_inr",
        )

    return payload


@router.post("/team")
async def create_eval_team(request: Request) -> JSONResponse:
    """Create a test team with a default route and an API key, then return the key.

    All the inserts share one transaction, so a failure cannot leave a team without a
    key. Only the key's hash is stored: this response is the one time it is visible.

    Raises:
        APIError: 404 if hooks are disabled, 400 for a bad body, 503 if Postgres fails.
    """
    _require_eval_hooks_enabled(request)
    payload = await _parse_eval_team_body(request)

    db_pool = request.app.state.db_pool
    if db_pool is None:
        raise APIError(503, "service_unavailable", "Database is unavailable.")

    team_name = f"eval-{uuid.uuid4().hex[:12]}"
    budget_micro_inr = int(round(payload.budget_inr * MICRO_INR_PER_INR))
    raw_key = f"tom_eval_{secrets.token_urlsafe(24)}"
    key_hash = hash_api_key(raw_key)
    key_prefix = raw_key[:12]

    try:
        async with db_connection(db_pool, EVAL_TEAM_DB_TIMEOUT_S) as conn:
            async with conn.transaction():
                team_id = await conn.fetchval(
                    """
                    INSERT INTO teams (name, budget_micro_inr, blocked_topics, is_eval)
                    VALUES ($1, $2, $3, TRUE)
                    RETURNING id
                    """,
                    team_name,
                    budget_micro_inr,
                    payload.blocked_topics,
                )
                route_id = await conn.fetchval(
                    """
                    INSERT INTO routes (team_id, name, policy)
                    VALUES ($1, 'default', 'cheapest')
                    RETURNING id
                    """,
                    team_id,
                )
                await conn.execute(
                    "UPDATE teams SET default_route_id = $1 WHERE id = $2",
                    route_id,
                    team_id,
                )
                await conn.execute(
                    """
                    INSERT INTO api_keys (team_id, key_hash, prefix, rpm)
                    VALUES ($1, $2, $3, $4)
                    """,
                    team_id,
                    key_hash,
                    key_prefix,
                    payload.rpm,
                )
    except Exception as exc:  # noqa: BLE001 - never log raw_key or DSN
        logger.warning("Failed to create eval team (%s)", type(exc).__name__)
        raise APIError(
            503,
            "service_unavailable",
            "Could not create eval team in database.",
        ) from exc

    return JSONResponse(status_code=200, content={"api_key": raw_key})


@router.get("/providers")
async def list_eval_providers(request: Request) -> JSONResponse:
    """Return the names of all providers that have an API key configured."""
    _require_eval_hooks_enabled(request)
    providers = request.app.state.settings.configured_providers()
    return JSONResponse(status_code=200, content={"providers": providers})
