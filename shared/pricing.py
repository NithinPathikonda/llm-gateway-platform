"""Converts token counts into integer micro-rupees (1 rupee = 1,000,000).

Shared by ``gateway/`` (budgets and traces) and ``worker/`` (eval reports), so both always
report the same cost for the same tokens.
"""

from __future__ import annotations

from decimal import ROUND_CEILING, Decimal

from shared.models import ModelConfig


def calculate_cost_micro_inr(
    input_tokens: int,
    output_tokens: int,
    model: ModelConfig,
    usd_inr: int,
) -> int:
    """Compute exact cost in integer micro-rupees using Decimal, rounding up once at the end.

    1 INR = 1,000,000 micro-rupees and prices are per 1,000,000 tokens, so the two
    1,000,000 factors cancel:
        micro_inr = (input_tokens * input_usd_per_1m + output_tokens * output_usd_per_1m) * usd_inr
    """
    if input_tokens <= 0 and output_tokens <= 0:
        return 0
    in_price = Decimal(str(model.input_usd_per_1m))
    out_price = Decimal(str(model.output_usd_per_1m))
    rate = Decimal(usd_inr)
    exact = (
        Decimal(max(0, input_tokens)) * in_price + Decimal(max(0, output_tokens)) * out_price
    ) * rate
    return int(exact.to_integral_value(rounding=ROUND_CEILING))
