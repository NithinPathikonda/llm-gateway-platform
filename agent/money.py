"""Exact Decimal-to-micro-rupee conversion and formatting for refund operations.

All monetary values in the database are stored as integer micro-rupees
(1 INR = 1,000,000 micro-rupees) so binary floating-point rounding never touches money.
"""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from typing import Any

MICRO_INR_PER_INR = 1_000_000
HUMAN_REVIEW_THRESHOLD_MICRO_INR = 1_000 * MICRO_INR_PER_INR  # INR 1,000.00
# Keep well below Postgres BIGINT max (9,223,372,036,854,775,807).
MAX_AMOUNT_MICRO_INR = 9_000_000_000_000 * MICRO_INR_PER_INR


class MoneyValidationError(ValueError):
    """Raised when a user- or model-supplied rupee amount is malformed or unsafe."""


def parse_amount_inr_to_micro(raw: Any) -> int:
    """Convert a rupee amount into integer micro-rupees using ``Decimal``.

    Rejects booleans, non-numeric values, ``NaN``, ``Infinity``, amounts with more than
    two decimal places (sub-paisa precision), and values that could overflow ``BIGINT``.

    Raises:
        MoneyValidationError: If ``raw`` cannot be represented safely in rupees/paise.
    """
    if raw is None or isinstance(raw, bool) or isinstance(raw, (dict, list, tuple, set)):
        raise MoneyValidationError("amount_inr must be a number with at most 2 decimal places.")

    if isinstance(raw, Decimal):
        dec = raw
    elif isinstance(raw, int):
        dec = Decimal(raw)
    elif isinstance(raw, float):
        if not math.isfinite(raw):
            raise MoneyValidationError("amount_inr must be a finite number.")
        dec = Decimal(str(raw))
    elif isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            raise MoneyValidationError("amount_inr must not be empty.")
        try:
            dec = Decimal(cleaned)
        except InvalidOperation as exc:
            raise MoneyValidationError("amount_inr must be a valid decimal number.") from exc
    else:
        raise MoneyValidationError("amount_inr has an unsupported type.")

    if not dec.is_finite():
        raise MoneyValidationError("amount_inr must be a finite number.")
    if dec.adjusted() > 15:
        # Stop here: turning a number like 1e900000 into an integer would freeze the service.
        raise MoneyValidationError("amount_inr exceeds the maximum supported value.")

    exponent = dec.as_tuple().exponent
    if not isinstance(exponent, int) or exponent < -2:
        raise MoneyValidationError("amount_inr cannot have more than 2 decimal places.")

    scaled = dec * Decimal(MICRO_INR_PER_INR)
    if scaled != scaled.to_integral_value():
        raise MoneyValidationError("amount_inr cannot have more than 2 decimal places.")

    micro = int(scaled.to_integral_exact())
    if abs(micro) > MAX_AMOUNT_MICRO_INR:
        raise MoneyValidationError("amount_inr exceeds the maximum supported value.")

    return micro


def format_micro_inr(amount_micro_inr: int) -> str:
    """Format integer micro-rupees as a two-decimal rupee string such as ``450.00``."""
    rupees = Decimal(int(amount_micro_inr)) / Decimal(MICRO_INR_PER_INR)
    return f"{rupees:.2f}"
