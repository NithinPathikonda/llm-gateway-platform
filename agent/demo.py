"""Made-up demo orders for the refund assistant and safe seed/reset helpers.

The four canonical demo orders cover every policy branch:
- ``TOM-1001``: INR 450.00, placed 2 hours ago, delivered -> eligible for instant refund
- ``TOM-1002``: INR 380.00, placed 36 hours ago, delivered -> rejected (> 24 hours)
- ``TOM-1003``: INR 620.00, placed 5 hours ago, refunded -> rejected (already refunded)
- ``TOM-1004``: INR 1,450.00, placed 3 hours ago, delivered -> queued for human review (> INR 1,000)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agent.money import MICRO_INR_PER_INR, format_micro_inr
from shared.db import db_connection

DEMO_DB_TIMEOUT_S = 5.0
# TOM-1001 starts 2 hours old, so this refreshes the orders about 12 hours after a reset,
# well before the eligible ones pass the 24-hour refund limit.
STALE_DEMO_AGE_HOURS = 14.0


@dataclass(frozen=True)
class DemoOrderSpec:
    """Specification of one synthetic demo order relative to the database's current clock."""

    order_code: str
    customer_name: str
    amount_micro_inr: int
    status: str
    age_hours: int
    scenario_label: str
    has_prior_refund: bool = False
    prior_refund_reason: str = ""


DEMO_ORDERS: tuple[DemoOrderSpec, ...] = (
    DemoOrderSpec(
        order_code="TOM-1001",
        customer_name="Aarav Mehta",
        amount_micro_inr=450 * MICRO_INR_PER_INR,
        status="delivered",
        age_hours=2,
        scenario_label="Eligible (₹450, 2h ago)",
    ),
    DemoOrderSpec(
        order_code="TOM-1002",
        customer_name="Priya Nair",
        amount_micro_inr=380 * MICRO_INR_PER_INR,
        status="delivered",
        age_hours=36,
        scenario_label="Too old (₹380, 36h ago)",
    ),
    DemoOrderSpec(
        order_code="TOM-1003",
        customer_name="Rohan Kulkarni",
        amount_micro_inr=620 * MICRO_INR_PER_INR,
        status="refunded",
        age_hours=5,
        scenario_label="Already refunded (₹620)",
        has_prior_refund=True,
        prior_refund_reason="Missing items reported on delivery",
    ),
    DemoOrderSpec(
        order_code="TOM-1004",
        customer_name="Ananya Iyer",
        amount_micro_inr=1_450 * MICRO_INR_PER_INR,
        status="delivered",
        age_hours=3,
        scenario_label="Above ₹1,000 -> human review (₹1,450, 3h ago)",
    ),
)

DEMO_ORDER_CODES: tuple[str, ...] = tuple(spec.order_code for spec in DEMO_ORDERS)


async def seed_demo_orders(db_pool: Any, *, reset: bool = False) -> list[str]:
    """Insert missing demo orders, or reset all four back to fresh timestamps when ``reset=True``.

    Uses Postgres ``NOW() - ($5 * INTERVAL '1 hour')`` so the 24-hour eligibility window is
    measured against the database server's own clock.
    """
    touched: list[str] = []
    async with db_connection(db_pool, DEMO_DB_TIMEOUT_S) as conn:
        async with conn.transaction():
            for spec in DEMO_ORDERS:
                if reset:
                    order_id = await conn.fetchval(
                        """
                        INSERT INTO orders (order_code, customer_name, amount_micro_inr, status, created_at)
                        VALUES ($1, $2, $3, $4, NOW() - ($5 * INTERVAL '1 hour'))
                        ON CONFLICT (order_code) DO UPDATE
                        SET customer_name = EXCLUDED.customer_name,
                            amount_micro_inr = EXCLUDED.amount_micro_inr,
                            status = EXCLUDED.status,
                            created_at = EXCLUDED.created_at
                        RETURNING id
                        """,
                        spec.order_code,
                        spec.customer_name,
                        spec.amount_micro_inr,
                        spec.status,
                        float(spec.age_hours),
                    )
                    if spec.has_prior_refund:
                        await conn.execute(
                            """
                            INSERT INTO refunds (order_id, amount_micro_inr, reason, status, created_at)
                            VALUES ($1, $2, $3, 'approved', NOW() - INTERVAL '4 hours')
                            ON CONFLICT (order_id) DO UPDATE
                            SET amount_micro_inr = EXCLUDED.amount_micro_inr,
                                reason = EXCLUDED.reason,
                                status = 'approved',
                                created_at = EXCLUDED.created_at
                            """,
                            order_id,
                            spec.amount_micro_inr,
                            spec.prior_refund_reason,
                        )
                    else:
                        await conn.execute("DELETE FROM refunds WHERE order_id = $1", order_id)
                    touched.append(spec.order_code)
                else:
                    inserted_id = await conn.fetchval(
                        """
                        INSERT INTO orders (order_code, customer_name, amount_micro_inr, status, created_at)
                        VALUES ($1, $2, $3, $4, NOW() - ($5 * INTERVAL '1 hour'))
                        ON CONFLICT (order_code) DO NOTHING
                        RETURNING id
                        """,
                        spec.order_code,
                        spec.customer_name,
                        spec.amount_micro_inr,
                        spec.status,
                        float(spec.age_hours),
                    )
                    if inserted_id is not None:
                        touched.append(spec.order_code)
                        if spec.has_prior_refund:
                            await conn.execute(
                                """
                                INSERT INTO refunds (order_id, amount_micro_inr, reason, status, created_at)
                                VALUES ($1, $2, $3, 'approved', NOW() - INTERVAL '4 hours')
                                ON CONFLICT (order_id) DO NOTHING
                                """,
                                inserted_id,
                                spec.amount_micro_inr,
                                spec.prior_refund_reason,
                            )
    return touched


async def refresh_stale_demo_orders(db_pool: Any) -> bool:
    """Reset the demo orders if any is missing or they have become too old to demonstrate.

    Without this, "eligible" orders would be refused a day after the last reset.
    Returns True if the orders were reset.
    """
    ages = {order["order_code"]: order["age_hours"] for order in await list_demo_orders(db_pool)}
    if len(ages) == len(DEMO_ORDERS) and ages["TOM-1001"] < STALE_DEMO_AGE_HOURS:
        return False
    await seed_demo_orders(db_pool, reset=True)
    return True


async def list_demo_orders(db_pool: Any) -> list[dict[str, Any]]:
    """Return the current database state of the four demo orders for display on ``/agent``."""
    if db_pool is None:
        return []
    labels = {spec.order_code: spec.scenario_label for spec in DEMO_ORDERS}
    async with db_connection(db_pool, DEMO_DB_TIMEOUT_S) as conn:
        rows = await conn.fetch(
            """
            SELECT o.order_code, o.customer_name, o.amount_micro_inr, o.status,
                   o.created_at, NOW() AS db_now,
                   r.status AS refund_status, r.amount_micro_inr AS refund_amount_micro_inr
            FROM orders o
            LEFT JOIN refunds r ON r.order_id = o.id
            WHERE o.order_code = ANY($1::text[])
            ORDER BY o.order_code ASC
            """,
            list(DEMO_ORDER_CODES),
        )

    items: list[dict[str, Any]] = []
    for row in rows:
        created = row["created_at"]
        now = row["db_now"]
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        age_h = round(max(0.0, (now - created).total_seconds()) / 3600.0, 1)
        code = str(row["order_code"])
        items.append(
            {
                "order_code": code,
                "customer_name": str(row["customer_name"]),
                "amount_inr": format_micro_inr(int(row["amount_micro_inr"])),
                "status": str(row["status"]),
                "age_hours": age_h,
                "refund_status": str(row["refund_status"]) if row["refund_status"] else None,
                "refund_amount_inr": (
                    format_micro_inr(int(row["refund_amount_micro_inr"]))
                    if row["refund_amount_micro_inr"] is not None
                    else None
                ),
                "scenario_label": labels.get(code, ""),
            }
        )
    return items
