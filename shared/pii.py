"""Linear-time personally identifiable information (PII) text redaction and logging filter.

Used by ``gateway/guardrails/pii.py`` to scrub incoming requests before they reach topic
classification, budgets, or providers, and by ``gateway/app.py`` and ``control/app.py``
to keep PII out of application and uvicorn logs.

Lives in ``shared/`` so ``control/`` can install the logging filter without importing
``gateway/``. Every regex is bounded so worst-case runtime stays O(n) on hostile input.
"""

from __future__ import annotations

import logging
import re
import traceback
import unicodedata
from typing import Any

# Used for matching only. Digits from every script (Hindi, Bengali, Tamil, full-width...)
# become ASCII, and unusual spaces and dashes become plain ones. Each character maps to
# exactly one character, so match positions still line up with the original text.
_MATCH_TRANSLATION: dict[int, str] = {
    code: str(unicodedata.decimal(chr(code)))
    for code in range(0x80, 0x10000)
    if unicodedata.decimal(chr(code), None) is not None
}
_MATCH_TRANSLATION.update(dict.fromkeys(map(ord, "\u00a0\u2007\u2009\u200a\u202f"), " "))
_MATCH_TRANSLATION.update(
    dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
)

# Every repeat below has a small fixed limit, so matching time grows linearly with length.
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])"
    r"[A-Za-z0-9._%+-]{1,64}@"
    r"(?:[A-Za-z0-9-]{1,63}\.){1,10}[A-Za-z]{2,24}"
    r"(?![A-Za-z0-9])"
)

# UPI IDs look like emails without a dot: "name@okaxis". The part after "@" is checked
# against known payment handles, so other uses of "@" are left alone.
_UPI_RE = re.compile(
    r"(?<![A-Za-z0-9._-])"
    r"[A-Za-z0-9._-]{2,64}@([A-Za-z]{2,20})"
    r"(?![A-Za-z0-9_])(?![.-][A-Za-z0-9])"
)
_UPI_HANDLES = frozenset(
    "ybl ibl axl paytm ptyes apl yapl rapl axisb fam jio airtel freecharge ikwik mbk slice"
    " superyes yescred kotak barodampay indus federal rbl cnrb pnb boi dbs hsbc citi".split()
)
_UPI_HANDLE_ENDINGS = ("upi", "bank", "axis", "sbi", "icici", "hdfc")

# 13 to 19 digits together, 4-4-4-4, or American Express 4-6-5. A checksum is tested too.
_CARD_RE = re.compile(
    r"(?<![A-Za-z0-9_+])(?=[2-6]|8[12])"
    r"(?:[0-9]{13,19}"
    r"|[0-9]{4}([ -]{1,2})[0-9]{4}\1[0-9]{4}\1[0-9]{4}"
    r"|3[47][0-9]{2}([ -]{1,2})[0-9]{6}\2[0-9]{5})"
    r"(?![A-Za-z0-9_])(?!\.[0-9])"
)

_PAN_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"[A-Za-z]{5}[0-9]{4}[A-Za-z]"
    r"(?![A-Za-z0-9])"
)

# 12 digits starting 2-9, together or as 4-4-4 with the same separator.
# "+" is excluded before it, so "+919876543210" is left for the phone rule.
_AADHAAR_RE = re.compile(
    r"(?<![A-Za-z0-9_+])"
    r"[2-9][0-9]{3}([ -]{0,2})[0-9]{4}\1[0-9]{4}"
    r"(?![A-Za-z0-9_])(?!-[0-9])(?!\.[0-9])"
)

# 10 digits starting 6-9, with separators anywhere: "98765 43210", "+91 (98765) 43210".
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9_])"  # not inside a longer number or word
    r"(?:(?:\(\+?91\)|\+?91|0091|0)[ -]{0,2})?"  # optional country code or leading 0
    r"(?:\((?=[0-9]{1,5}\)))?"  # optional "(" when its ")" follows
    r"[6-9](?:[ ()-]{0,2}[0-9]){9}"  # 10 digits, up to 2 separators between them
    r"(?![A-Za-z0-9_])(?!\.[0-9])"  # not followed by more of a number or word
)

# "Mob-98765..." is a phone number, but "TOM-98765..." is an order code. A number joined to
# a word by a hyphen is redacted only when that word is one of these labels.
_LABEL_BEFORE_HYPHEN_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:ph|phn|phone|mob|mobile|tel|telephone|cell|contact|call|whatsapp|wa"
    r"|no|num|number|card|cc|aadhaar|aadhar|adhaar|uid|uidai)[ .:]?$",
    re.IGNORECASE,
)

# Order matters. UPI comes before PHONE because "9876543210@ybl" is one payment ID, and
# CARD comes before AADHAAR because the first 12 digits of a card can look like an Aadhaar.
_PII_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (_EMAIL_RE, "[EMAIL]"),
    (_UPI_RE, "[UPI]"),
    (_CARD_RE, "[CARD]"),
    (_PAN_RE, "[PAN]"),
    (_AADHAAR_RE, "[AADHAAR]"),
    (_PHONE_RE, "[PHONE]"),
)


def _is_part_of_code(text: str, start: int, previous_end: int) -> bool:
    """Return True if the number at ``start`` belongs to an order code or decimal.

    Examples: "TOM-9876543210" and "1.9876543210" are codes; "Mob-9876543210" and
    "No.9876543210" are not. ``previous_end`` is where the last redacted value ended, so
    both numbers in "9876543210-9123456789" are redacted.
    """
    if start < 2 or text[start - 1] not in "-.":
        return False
    before = text[start - 2]
    if text[start - 1] == ".":
        return before.isdigit()
    if not (before.isascii() and before.isalnum()) or previous_end == start - 1:
        return False
    return _LABEL_BEFORE_HYPHEN_RE.search(text[max(0, start - 14) : start - 1]) is None


def _passes_card_checksum(candidate: str) -> bool:
    """Return True if the digits pass the Luhn check that every bank card number passes.

    About 9 in 10 ordinary long numbers fail it, so most of them are left readable.
    """
    digits = [int(ch) for ch in candidate if ch.isdigit()]
    doubled = (d * 2 - 9 if d > 4 else d * 2 for d in digits[-2::-2])
    return (sum(digits[-1::-2]) + sum(doubled)) % 10 == 0


def _is_upi_handle(handle: str) -> bool:
    """Return True if the text after "@" is a bank or payment app, such as ``okaxis``."""
    name = handle.lower()
    return name in _UPI_HANDLES or name.endswith(_UPI_HANDLE_ENDINGS)


def _is_genuine(pattern: re.Pattern[str], match: re.Match[str]) -> bool:
    """Run the extra check that card numbers and UPI IDs need. Other rules need none."""
    if pattern is _CARD_RE:
        return _passes_card_checksum(match.group())
    if pattern is _UPI_RE:
        return _is_upi_handle(match.group(1))
    return True


def _apply_rule(text: str, pattern: re.Pattern[str], replacement: str) -> tuple[str, bool]:
    """Replace every match of one pattern and report whether anything changed."""
    normalized = text.translate(_MATCH_TRANSLATION)
    is_number = pattern in (_CARD_RE, _AADHAAR_RE, _PHONE_RE)
    parts: list[str] = []
    last_end = 0
    position = 0
    while match := pattern.search(normalized, position):
        start, end = match.span()
        if not _is_genuine(pattern, match):
            # A real card may start inside this match, after an unrelated number.
            position = start + 1
            continue
        position = end
        if is_number and _is_part_of_code(normalized, start, last_end):
            continue
        parts.append(text[last_end:start])
        parts.append(replacement)
        last_end = end
    if not parts:
        return text, False
    parts.append(text[last_end:])
    return "".join(parts), True


def redact_text_with_flag(text: str) -> tuple[str, bool]:
    """Redact emails, UPI IDs, cards, PANs, Aadhaar numbers and Indian mobile phones.

    Rules run in fixed order: ``[EMAIL]``, ``[UPI]``, ``[CARD]``, ``[PAN]``, ``[AADHAAR]``,
    ``[PHONE]``.
    Digits from other scripts, such as Devanagari, are converted for matching only.

    Example:
        ``"Call me on 98765 43210"`` -> ``("Call me on [PHONE]", True)``

    Returns:
        ``(redacted_text, changed)`` where ``changed`` is True if anything was replaced.
    """
    if not text:
        return text, False
    current = text
    changed = False
    for pattern, replacement in _PII_RULES:
        current, rule_changed = _apply_rule(current, pattern, replacement)
        if rule_changed:
            changed = True
    return current, changed


def redact_text(text: str) -> str:
    """Return ``text`` with every kind of personal detail listed above replaced.

    Example:
        ``"Order TOM-1001 for alice@example.com"`` -> ``"Order TOM-1001 for [EMAIL]"``
    """
    redacted, _ = redact_text_with_flag(text)
    return redacted


def _redact_arg(value: Any) -> Any:
    """Recursively redact PII inside unformatted logging arguments."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        redacted, changed = redact_text_with_flag(str(value))
        return redacted if changed else value
    if isinstance(value, tuple):
        return tuple(_redact_arg(v) for v in value)
    if isinstance(value, list):
        return [_redact_arg(v) for v in value]
    if isinstance(value, dict):
        return {k: _redact_arg(v) for k, v in value.items()}
    return value


def redact_log_record(record: logging.LogRecord) -> None:
    """Redact message, format arguments, and exception traceback on a LogRecord in place."""
    if record.args:
        # Keep the arguments where possible: uvicorn's access log reads them one by one.
        original_msg, original_args = record.msg, record.args
        record.args = _redact_arg(original_args)
        try:
            message = record.getMessage()
            safe = redact_text(message) == message
        except Exception:  # noqa: BLE001 - "%d" cannot format "[PHONE]", for example
            safe = False
        if not safe:
            try:
                message = str(original_msg) % original_args
            except Exception:  # noqa: BLE001 - the caller's format string was already wrong
                message = f"{original_msg} {original_args}"
            record.msg = redact_text(message)
            record.args = None
    elif record.msg is not None:
        record.msg = redact_text(str(record.msg))

    if record.exc_info:
        exc_type, exc_val, exc_tb = record.exc_info
        if exc_type is not None:
            raw_tb = "".join(traceback.format_exception(exc_type, exc_val, exc_tb)).rstrip("\n")
            record.exc_text = redact_text(raw_tb)
            # Clear exc_info so formatters use our redacted exc_text and never re-format raw PII.
            record.exc_info = None
    elif record.exc_text:
        record.exc_text = redact_text(record.exc_text)


class PIIRedactionFilter(logging.Filter):
    """Logging filter attached to loggers and handlers by ``install_pii_logging_filter()``.

    Strips PII from log messages, format arguments, and formatted exception tracebacks.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Redact ``record`` in place and allow it to be emitted."""
        redact_log_record(record)
        return True


_FILTER_INSTANCE = PIIRedactionFilter()
_FACTORY_INSTALLED = False

_NAMED_LOGGERS = (
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
    "fastapi",
    "gateway",
    "control",
)


def _attach_filter_once(target: logging.Logger | logging.Handler) -> None:
    """Attach the shared PII filter to ``target`` if it is not already attached."""
    if not any(isinstance(f, PIIRedactionFilter) for f in target.filters):
        target.addFilter(_FILTER_INSTANCE)


def install_pii_logging_filter() -> None:
    """Install PII redaction across existing loggers, uvicorn loggers, and future loggers.

    Idempotent: safe to call from both gateway and control app factories and tests.
    """
    global _FACTORY_INSTALLED

    root = logging.getLogger()
    _attach_filter_once(root)
    for handler in root.handlers:
        _attach_filter_once(handler)

    for name in _NAMED_LOGGERS:
        lgr = logging.getLogger(name)
        _attach_filter_once(lgr)
        for handler in lgr.handlers:
            _attach_filter_once(handler)

    for obj in list(logging.Logger.manager.loggerDict.values()):
        if isinstance(obj, logging.Logger):
            _attach_filter_once(obj)
            for handler in obj.handlers:
                _attach_filter_once(handler)

    # Wrap the LogRecord factory once so loggers created later are also covered automatically.
    if not _FACTORY_INSTALLED:
        prev_factory = logging.getLogRecordFactory()

        def _pii_record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
            """Create a LogRecord via the previous factory and redact it immediately."""
            record = prev_factory(*args, **kwargs)
            redact_log_record(record)
            return record

        logging.setLogRecordFactory(_pii_record_factory)
        _FACTORY_INSTALLED = True
