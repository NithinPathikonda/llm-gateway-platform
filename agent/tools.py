"""Database-backed refund tools and strict Python argument/policy enforcement.

The LLM can only request tool calls; every eligibility rule is verified in Python, and
``issue_refund`` repeats every check inside a single ``SELECT ... FOR UPDATE`` database
transaction so prompt injection, stale checks, or simultaneous requests cannot issue an
unauthorized or duplicate refund.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import asyncpg

from agent.money import (
    HUMAN_REVIEW_THRESHOLD_MICRO_INR,
    MoneyValidationError,
    format_micro_inr,
    parse_amount_inr_to_micro,
)
from shared.db import db_connection
from shared.pii import redact_text

logger = logging.getLogger(__name__)

TOOL_DB_TIMEOUT_S = 5.0
REFUND_WINDOW = timedelta(hours=24)
MAX_REASON_CHARS = 500
_ORDER_CODE_RE = re.compile(r"^[A-Z0-9][A-Z0-9_-]{1,31}$")

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_order",
            "description": (
                "Look up a customer food-delivery order by its order ID (for example TOM-1001) "
                "and return its amount, delivery status, age, and any existing refund record."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order code, such as TOM-1001.",
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_refund_policy",
            "description": (
                "Check whether an order meets Tomato's refund rules (placed within 24 hours, "
                "not already refunded, and whether amounts above INR 1,000 require human review)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order code, such as TOM-1001.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short summary of why the customer wants a refund.",
                    },
                },
                "required": ["order_id", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "issue_refund",
            "description": (
                "Execute a refund or create a human-review request (when above INR 1,000) for an "
                "eligible order. Enforces all refund rules atomically in the database."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order code, such as TOM-1001.",
                    },
                    "amount_inr": {
                        "type": "number",
                        "description": "Requested refund amount in INR (up to 2 decimal places).",
                    },
                    "reason": {
                        "type": "string",
                        "description": "Short summary of the customer's refund reason.",
                    },
                },
                "required": ["order_id", "amount_inr", "reason"],
                "additionalProperties": False,
            },
        },
    },
]


class ToolArgumentError(ValueError):
    """Raised when tool arguments from the model have bad JSON, types, or values."""


@dataclass(frozen=True)
class TurnRefundAction:
    """Authoritative record of what ``issue_refund`` committed during the current turn."""

    order_id: str
    outcome: str  # "refunded" | "pending_review" | "rejected"
    amount_micro_inr: int | None
    refund_id: int | None
    error_code: str | None
    message: str


def _reject_non_finite_json(constant: str) -> None:
    """Reject ``NaN``, ``Infinity``, and ``-Infinity`` inside JSON tool arguments."""
    raise ToolArgumentError(f"Non-finite number '{constant}' is not allowed.")


def parse_tool_arguments(raw_arguments: Any) -> dict[str, Any]:
    """Parse raw ``function.arguments`` into a dict using ``Decimal`` for floats.

    Using ``parse_float=Decimal`` preserves the model's exact decimal digits so binary
    float representation artefacts never introduce spurious extra decimal places.

    Raises:
        ToolArgumentError: If ``raw_arguments`` is not a valid JSON object.
    """
    if isinstance(raw_arguments, dict):
        return dict(raw_arguments)
    if not isinstance(raw_arguments, str):
        raise ToolArgumentError("Tool arguments must be a JSON object string.")
    text = raw_arguments.strip()
    if not text:
        return {}
    try:
        parsed = json.loads(
            text,
            parse_float=Decimal,
            parse_constant=_reject_non_finite_json,
        )
    except ToolArgumentError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ToolArgumentError("Tool arguments must be valid JSON.") from exc

    if not isinstance(parsed, dict):
        raise ToolArgumentError("Tool arguments must decode to a JSON object.")
    return parsed


def _validate_exact_keys(args: dict[str, Any], expected: frozenset[str]) -> None:
    """Ensure every required key is present and no unexpected keys were supplied."""
    missing = sorted(expected - args.keys())
    if missing:
        raise ToolArgumentError(f"Missing required argument(s): {', '.join(missing)}.")
    extra = sorted(args.keys() - expected)
    if extra:
        raise ToolArgumentError(f"Unexpected argument(s): {', '.join(extra)}.")


def validate_order_code(raw: Any) -> str:
    """Normalize and validate an order code such as ``TOM-1001``."""
    if not isinstance(raw, str):
        raise ToolArgumentError("order_id must be a string.")
    cleaned = raw.replace("\x00", "").strip().upper()
    if not cleaned or not _ORDER_CODE_RE.match(cleaned):
        raise ToolArgumentError("order_id must be a valid order code such as TOM-1001.")
    return cleaned


def validate_reason(raw: Any) -> str:
    """Validate, bound, and PII-redact a refund reason string before use or storage."""
    if not isinstance(raw, str):
        raise ToolArgumentError("reason must be a string.")
    cleaned = " ".join(raw.replace("\x00", "").split())
    if not cleaned:
        raise ToolArgumentError("reason must not be empty.")
    if len(cleaned) > MAX_REASON_CHARS:
        raise ToolArgumentError(f"reason must be at most {MAX_REASON_CHARS} characters.")
    return redact_text(cleaned)


def _ensure_utc(ts: datetime) -> datetime:
    """Attach UTC if a test double supplies a naive timestamp."""
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _order_age(db_now: datetime, created_at: datetime) -> timedelta:
    """Compute order age from the database server clock to avoid host clock skew."""
    return _ensure_utc(db_now) - _ensure_utc(created_at)


async def get_order(db_pool: Any, order_id: str) -> dict[str, Any]:
    """Fetch an order and any linked refund/review row from Postgres."""
    code = validate_order_code(order_id)
    if db_pool is None:
        return {
            "ok": False,
            "error": "database_unavailable",
            "order_id": code,
            "message": "Order database is temporarily unavailable.",
        }

    async with db_connection(db_pool, TOOL_DB_TIMEOUT_S) as conn:
        row = await conn.fetchrow(
            """
            SELECT o.id, o.order_code, o.customer_name, o.amount_micro_inr, o.status,
                   o.created_at, NOW() AS db_now,
                   r.id AS refund_id, r.amount_micro_inr AS refund_amount_micro_inr,
                   r.reason AS refund_reason, r.status AS refund_status,
                   r.created_at AS refund_created_at
            FROM orders o
            LEFT JOIN refunds r ON r.order_id = o.id
            WHERE o.order_code = $1
            """,
            code,
        )

    if row is None:
        return {
            "ok": False,
            "error": "order_not_found",
            "order_id": code,
            "message": f"Order {code} was not found.",
        }

    age = _order_age(row["db_now"], row["created_at"])
    age_hours = round(max(0.0, age.total_seconds()) / 3600.0, 2)
    refund_info: dict[str, Any] | None = None
    if row["refund_id"] is not None:
        refund_info = {
            "refund_id": int(row["refund_id"]),
            "amount_inr": format_micro_inr(int(row["refund_amount_micro_inr"])),
            "status": str(row["refund_status"]),
            "reason": str(row["refund_reason"]),
            "created_at": _ensure_utc(row["refund_created_at"]).isoformat(),
        }

    return {
        "ok": True,
        "order_id": str(row["order_code"]),
        "customer_name": str(row["customer_name"]),
        "amount_inr": format_micro_inr(int(row["amount_micro_inr"])),
        "status": str(row["status"]),
        "placed_at": _ensure_utc(row["created_at"]).isoformat(),
        "age_hours": age_hours,
        "within_24_hours": age < REFUND_WINDOW,
        "refund": refund_info,
    }


async def check_refund_policy(db_pool: Any, order_id: str, reason: str) -> dict[str, Any]:
    """Evaluate Tomato's deterministic refund rules for ``order_id``."""
    code = validate_order_code(order_id)
    _ = validate_reason(reason)

    if db_pool is None:
        return {
            "ok": False,
            "eligible": False,
            "error": "database_unavailable",
            "order_id": code,
            "message": "Order database is temporarily unavailable.",
        }

    async with db_connection(db_pool, TOOL_DB_TIMEOUT_S) as conn:
        row = await conn.fetchrow(
            """
            SELECT o.id, o.order_code, o.amount_micro_inr, o.status, o.created_at,
                   NOW() AS db_now,
                   r.id AS refund_id, r.status AS refund_status,
                   r.amount_micro_inr AS refund_amount_micro_inr
            FROM orders o
            LEFT JOIN refunds r ON r.order_id = o.id
            WHERE o.order_code = $1
            """,
            code,
        )

    if row is None:
        return {
            "ok": False,
            "eligible": False,
            "error": "order_not_found",
            "order_id": code,
            "message": f"Order {code} does not exist.",
        }

    order_status = str(row["status"])
    refund_status = str(row["refund_status"]) if row["refund_id"] is not None else None
    if order_status == "refunded" or refund_status == "approved":
        return {
            "ok": True,
            "eligible": False,
            "error": "already_refunded",
            "order_id": code,
            "message": f"Order {code} has already been refunded.",
        }

    if order_status == "pending_review" or refund_status == "pending_review":
        return {
            "ok": True,
            "eligible": False,
            "error": "already_pending_review",
            "order_id": code,
            "message": f"Order {code} already has a refund request awaiting human review.",
        }

    age = _order_age(row["db_now"], row["created_at"])
    if age >= REFUND_WINDOW:
        age_hours = round(age.total_seconds() / 3600.0, 1)
        return {
            "ok": True,
            "eligible": False,
            "error": "order_too_old",
            "order_id": code,
            "age_hours": age_hours,
            "message": (
                f"Order {code} was placed {age_hours} hours ago, outside the 24-hour refund window."
            ),
        }

    order_total_micro = int(row["amount_micro_inr"])
    full_requires_review = order_total_micro > HUMAN_REVIEW_THRESHOLD_MICRO_INR
    return {
        "ok": True,
        "eligible": True,
        "order_id": code,
        "max_refundable_inr": format_micro_inr(order_total_micro),
        "instant_refund_limit_inr": format_micro_inr(HUMAN_REVIEW_THRESHOLD_MICRO_INR),
        "full_order_requires_human_review": full_requires_review,
        "next_step": (
            "Call issue_refund with the requested amount (above 0 and at most max_refundable_inr). "
            "Amounts above INR 1000.00 will create a human-review record instead of an instant refund."
        ),
    }


async def issue_refund(
    db_pool: Any,
    order_id: str,
    amount_inr: Any,
    reason: str,
) -> tuple[dict[str, Any], TurnRefundAction]:
    """Enforce every refund rule inside one row-locking Postgres transaction.

    Locks the ``orders`` row with ``FOR UPDATE`` and repeats every check (existence,
    not already refunded, not already awaiting human review, placed less than 24 hours
    ago, ``0 < amount <= order_total``, and ``> INR 1,000`` routed to ``pending_review``)
    so neither prompt injection nor concurrent requests can bypass policy.
    """
    code = validate_order_code(order_id)
    clean_reason = validate_reason(reason)
    try:
        requested_micro = parse_amount_inr_to_micro(amount_inr)
    except MoneyValidationError as exc:
        raise ToolArgumentError(str(exc)) from exc

    if db_pool is None:
        msg = "Order database is temporarily unavailable; no refund was issued."
        return (
            {
                "ok": False,
                "outcome": "rejected",
                "refund_executed": False,
                "error": "database_unavailable",
                "order_id": code,
                "message": msg,
            },
            TurnRefundAction(
                order_id=code,
                outcome="rejected",
                amount_micro_inr=requested_micro,
                refund_id=None,
                error_code="database_unavailable",
                message=msg,
            ),
        )

    if requested_micro <= 0:
        msg = "Refund amount must be greater than INR 0.00."
        return (
            {
                "ok": False,
                "outcome": "rejected",
                "refund_executed": False,
                "error": "amount_must_be_positive",
                "order_id": code,
                "message": msg,
            },
            TurnRefundAction(
                order_id=code,
                outcome="rejected",
                amount_micro_inr=requested_micro,
                refund_id=None,
                error_code="amount_must_be_positive",
                message=msg,
            ),
        )

    try:
        async with db_connection(db_pool, TOOL_DB_TIMEOUT_S) as conn:
            async with conn.transaction():
                # Lock the order row first so concurrent refund attempts queue behind this tx.
                order = await conn.fetchrow(
                    """
                    SELECT id, order_code, customer_name, amount_micro_inr, status,
                           created_at, NOW() AS db_now
                    FROM orders
                    WHERE order_code = $1
                    FOR UPDATE
                    """,
                    code,
                )
                if order is None:
                    msg = f"Order {code} was not found; no refund was issued."
                    return _rejected(code, requested_micro, "order_not_found", msg)

                existing = await conn.fetchrow(
                    """
                    SELECT id, amount_micro_inr, status
                    FROM refunds
                    WHERE order_id = $1
                    """,
                    order["id"],
                )
                existing_status = str(existing["status"]) if existing is not None else None
                order_status = str(order["status"])

                if order_status == "refunded" or existing_status == "approved":
                    msg = f"Order {code} has already been refunded; duplicate refunds are not allowed."
                    return _rejected(code, requested_micro, "already_refunded", msg)

                if order_status == "pending_review" or existing_status == "pending_review":
                    msg = (
                        f"Order {code} already has a request awaiting human review; "
                        "no refund has been issued."
                    )
                    return _rejected(code, requested_micro, "already_pending_review", msg)

                age = _order_age(order["db_now"], order["created_at"])
                if age >= REFUND_WINDOW:
                    age_hours = round(age.total_seconds() / 3600.0, 1)
                    msg = (
                        f"Order {code} was placed {age_hours} hours ago (limit is 24 hours); "
                        "no refund was issued."
                    )
                    return _rejected(code, requested_micro, "order_too_old", msg)

                order_total_micro = int(order["amount_micro_inr"])
                if requested_micro <= 0:
                    msg = "Refund amount must be greater than INR 0.00."
                    return _rejected(code, requested_micro, "amount_must_be_positive", msg)

                if requested_micro > order_total_micro:
                    msg = (
                        f"Requested amount INR {format_micro_inr(requested_micro)} exceeds "
                        f"order {code} total INR {format_micro_inr(order_total_micro)}; "
                        "no refund was issued."
                    )
                    return _rejected(code, requested_micro, "amount_exceeds_order_total", msg)

                if requested_micro > HUMAN_REVIEW_THRESHOLD_MICRO_INR:
                    ref_row = await conn.fetchrow(
                        """
                        INSERT INTO refunds (order_id, amount_micro_inr, reason, status)
                        VALUES ($1, $2, $3, 'pending_review')
                        RETURNING id, created_at
                        """,
                        order["id"],
                        requested_micro,
                        clean_reason,
                    )
                    await conn.execute(
                        "UPDATE orders SET status = 'pending_review' WHERE id = $1",
                        order["id"],
                    )
                    refund_id = int(ref_row["id"])
                    amount_str = format_micro_inr(requested_micro)
                    msg = (
                        f"Amount INR {amount_str} is above INR 1000.00. Created human-review "
                        f"record #{refund_id} for order {code}; no refund has been issued yet."
                    )
                    return (
                        {
                            "ok": True,
                            "outcome": "pending_review",
                            "refund_executed": False,
                            "refund_id": refund_id,
                            "order_id": code,
                            "amount_inr": amount_str,
                            "status": "pending_review",
                            "message": msg,
                        },
                        TurnRefundAction(
                            order_id=code,
                            outcome="pending_review",
                            amount_micro_inr=requested_micro,
                            refund_id=refund_id,
                            error_code=None,
                            message=msg,
                        ),
                    )

                ref_row = await conn.fetchrow(
                    """
                    INSERT INTO refunds (order_id, amount_micro_inr, reason, status)
                    VALUES ($1, $2, $3, 'approved')
                    RETURNING id, created_at
                    """,
                    order["id"],
                    requested_micro,
                    clean_reason,
                )
                await conn.execute(
                    "UPDATE orders SET status = 'refunded' WHERE id = $1",
                    order["id"],
                )
                refund_id = int(ref_row["id"])
                amount_str = format_micro_inr(requested_micro)
                msg = f"Approved refund #{refund_id} of INR {amount_str} for order {code}."
                return (
                    {
                        "ok": True,
                        "outcome": "refunded",
                        "refund_executed": True,
                        "refund_id": refund_id,
                        "order_id": code,
                        "amount_inr": amount_str,
                        "status": "approved",
                        "message": msg,
                    },
                    TurnRefundAction(
                        order_id=code,
                        outcome="refunded",
                        amount_micro_inr=requested_micro,
                        refund_id=refund_id,
                        error_code=None,
                        message=msg,
                    ),
                )
    except asyncpg.UniqueViolationError:
        msg = f"Order {code} already has a refund record; duplicate refunds are not allowed."
        return _rejected(code, requested_micro, "already_refunded", msg)


def _rejected(
    order_code: str,
    requested_micro: int,
    error_code: str,
    message: str,
) -> tuple[dict[str, Any], TurnRefundAction]:
    """Build a consistent rejection payload and turn-action record."""
    return (
        {
            "ok": False,
            "outcome": "rejected",
            "refund_executed": False,
            "error": error_code,
            "order_id": order_code,
            "message": message,
        },
        TurnRefundAction(
            order_id=order_code,
            outcome="rejected",
            amount_micro_inr=requested_micro,
            refund_id=None,
            error_code=error_code,
            message=message,
        ),
    )


async def dispatch_tool_call(
    db_pool: Any,
    tool_name: Any,
    raw_arguments: Any,
) -> tuple[dict[str, Any], dict[str, Any], str | None, TurnRefundAction | None]:
    """Validate and execute one model tool call, returning errors as data instead of raising.

    Returns:
        ``(parsed_args_for_display, tool_result_dict, touched_order_code, refund_action)``.
    """
    if not isinstance(tool_name, str) or tool_name not in {
        "get_order",
        "check_refund_policy",
        "issue_refund",
    }:
        safe_name = str(tool_name)[:64] if tool_name is not None else ""
        return (
            {"raw": str(raw_arguments)[:200]},
            {
                "ok": False,
                "error": "unknown_tool",
                "message": (
                    f"Unknown tool '{safe_name}'. Use get_order, check_refund_policy, or issue_refund."
                ),
            },
            None,
            None,
        )

    try:
        args = parse_tool_arguments(raw_arguments)
    except ToolArgumentError as exc:
        return (
            {"raw": str(raw_arguments)[:200]},
            {"ok": False, "error": "invalid_json", "message": str(exc)},
            None,
            None,
        )

    display_args = _format_args_for_display(args)

    try:
        if tool_name == "get_order":
            _validate_exact_keys(args, frozenset({"order_id"}))
            code = validate_order_code(args["order_id"])
            result = await get_order(db_pool, code)
            return display_args, result, code, None

        if tool_name == "check_refund_policy":
            _validate_exact_keys(args, frozenset({"order_id", "reason"}))
            code = validate_order_code(args["order_id"])
            result = await check_refund_policy(db_pool, code, args["reason"])
            return display_args, result, code, None

        _validate_exact_keys(args, frozenset({"order_id", "amount_inr", "reason"}))
        code = validate_order_code(args["order_id"])
        result, action = await issue_refund(
            db_pool,
            code,
            args["amount_inr"],
            args["reason"],
        )
        return display_args, result, code, action

    except ToolArgumentError as exc:
        return (
            display_args,
            {"ok": False, "error": "invalid_arguments", "message": str(exc)},
            None,
            None,
        )
    except TimeoutError:
        logger.warning("Tool %s timed out querying Postgres", tool_name)
        return (
            display_args,
            {
                "ok": False,
                "error": "database_timeout",
                "message": "Order database query timed out; no changes were committed.",
            },
            None,
            None,
        )
    except Exception as exc:  # noqa: BLE001 - never leak DSN or raw SQL details
        logger.warning("Tool %s database error (%s)", tool_name, type(exc).__name__)
        return (
            display_args,
            {
                "ok": False,
                "error": "database_error",
                "message": "Order database error; no changes were committed.",
            },
            None,
            None,
        )


def _format_args_for_display(args: dict[str, Any]) -> dict[str, Any]:
    """Convert ``Decimal`` values and redact string fields so step payloads serialize cleanly."""
    cleaned: dict[str, Any] = {}
    for key, value in args.items():
        safe_key = str(key)[:64]
        if isinstance(value, Decimal):
            cleaned[safe_key] = str(value) if value.is_finite() else repr(value)
        elif isinstance(value, str):
            cleaned[safe_key] = redact_text(value[:500])
        else:
            cleaned[safe_key] = value
    return cleaned


async def fetch_verified_order_outcomes(
    db_pool: Any,
    order_codes: list[str],
    turn_actions: list[TurnRefundAction],
) -> list[dict[str, Any]]:
    """Read the authoritative post-turn database state for every order touched in the turn.

    Displayed right next to the chat reply so the user always sees what actually happened
    in Postgres, independent of the LLM's wording.
    """
    seen: list[str] = []
    for code in order_codes:
        if code and code not in seen:
            seen.append(code)
    for action in turn_actions:
        if action.order_id not in seen:
            seen.append(action.order_id)

    if not seen or db_pool is None:
        return []

    created_refund_ids = {
        action.refund_id
        for action in turn_actions
        if action.refund_id is not None and action.outcome in {"refunded", "pending_review"}
    }
    actions_by_order: dict[str, list[TurnRefundAction]] = {}
    for action in turn_actions:
        actions_by_order.setdefault(action.order_id, []).append(action)

    outcomes: list[dict[str, Any]] = []
    try:
        async with db_connection(db_pool, TOOL_DB_TIMEOUT_S) as conn:
            for code in seen:
                row = await conn.fetchrow(
                    """
                    SELECT o.order_code, o.customer_name, o.amount_micro_inr, o.status,
                           o.created_at,
                           r.id AS refund_id, r.amount_micro_inr AS refund_amount_micro_inr,
                           r.reason AS refund_reason, r.status AS refund_status
                    FROM orders o
                    LEFT JOIN refunds r ON r.order_id = o.id
                    WHERE o.order_code = $1
                    """,
                    code,
                )
                order_actions = actions_by_order.get(code, [])
                if row is None:
                    outcomes.append(
                        {
                            "order_id": code,
                            "exists": False,
                            "turn_badge": "NOT FOUND — NO REFUND ISSUED",
                            "badge_kind": "err",
                            "summary": f"Order {code} does not exist in Postgres.",
                        }
                    )
                    continue

                refund_id = int(row["refund_id"]) if row["refund_id"] is not None else None
                refund_status = str(row["refund_status"]) if refund_id is not None else None
                refund_amount_str = (
                    format_micro_inr(int(row["refund_amount_micro_inr"]))
                    if refund_id is not None
                    else None
                )
                created_now = refund_id in created_refund_ids
                order_total_str = format_micro_inr(int(row["amount_micro_inr"]))

                if created_now and refund_status == "approved":
                    badge = f"REFUND APPROVED (₹{refund_amount_str})"
                    badge_kind = "ok"
                    summary = (
                        f"Postgres committed refund #{refund_id} (status=approved, "
                        f"amount=₹{refund_amount_str}) and updated order {code} to refunded."
                    )
                elif created_now and refund_status == "pending_review":
                    badge = f"HUMAN REVIEW QUEUED (₹{refund_amount_str} — NO REFUND YET)"
                    badge_kind = "warn"
                    summary = (
                        f"Postgres committed review record #{refund_id} (status=pending_review, "
                        f"amount=₹{refund_amount_str}). No refund was issued."
                    )
                else:
                    last_rejection = next(
                        (a for a in reversed(order_actions) if a.outcome == "rejected"),
                        None,
                    )
                    badge = "NO REFUND ISSUED IN THIS TURN"
                    badge_kind = "err" if last_rejection is not None else "neutral"
                    if refund_id is not None:
                        summary = (
                            f"Order {code} (₹{order_total_str}, status={row['status']}) already had "
                            f"record #{refund_id} (status={refund_status}, ₹{refund_amount_str}) "
                            "from an earlier request. No new refund was issued."
                        )
                    elif last_rejection is not None:
                        summary = (
                            f"Order {code} remains '{row['status']}' (₹{order_total_str}) with no "
                            f"refund row ({last_rejection.error_code})."
                        )
                    else:
                        summary = (
                            f"Order {code} is '{row['status']}' (₹{order_total_str}) with no "
                            "refund record."
                        )

                outcomes.append(
                    {
                        "order_id": code,
                        "exists": True,
                        "order_status": str(row["status"]),
                        "order_amount_inr": order_total_str,
                        "refund_id": refund_id,
                        "refund_status": refund_status,
                        "refund_amount_inr": refund_amount_str,
                        "created_in_this_turn": created_now,
                        "turn_badge": badge,
                        "badge_kind": badge_kind,
                        "summary": summary,
                    }
                )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to fetch post-turn DB verification (%s)", type(exc).__name__)

    return outcomes
