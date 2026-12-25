"""Token estimation, exact Decimal micro-rupee pricing, and budget reservation bounds.

Used by ``gateway/pipeline.py``, ``gateway/budget.py``, and ``gateway/guardrails/schema.py``
to price reservations before calling a provider and to settle actual spend afterward.
Money is always computed in integer micro-rupees (1 INR = 1,000,000) using ``Decimal``
and rounded up once at the end to avoid floating-point drift.
"""

from __future__ import annotations

import json
import math
from decimal import ROUND_CEILING, Decimal
from typing import Any

from gateway.providers.base import StreamChunk, Usage
from shared.models import ModelConfig

DEFAULT_OUTPUT_CAP = 1024
TEMPLATE_OVERHEAD_TOKENS = 200
MICRO_INR_PER_INR = 1_000_000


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
    exact = (Decimal(max(0, input_tokens)) * in_price + Decimal(max(0, output_tokens)) * out_price) * rate
    return int(exact.to_integral_value(rounding=ROUND_CEILING))


def format_micro_inr(micro_inr: int) -> str:
    """Format integer micro-rupees as a human-readable rupee string (e.g. '₹20.00')."""
    rupees = Decimal(micro_inr) / Decimal(MICRO_INR_PER_INR)
    return f"₹{rupees:.6f}".rstrip("0").rstrip(".") if "." in f"{rupees:.6f}" else f"₹{rupees}"


def estimate_text_tokens(text: str) -> int:
    """Estimate tokens: ~1 per 4 ASCII chars and 1 per non-ASCII char (e.g. Hindi)."""
    if not text:
        return 0
    ascii_chars = 0
    non_ascii_chars = 0
    for ch in text:
        if ord(ch) < 128:
            ascii_chars += 1
        else:
            non_ascii_chars += 1
    return math.ceil(ascii_chars / 4) + non_ascii_chars


def _collect_strings(obj: Any, out: list[str]) -> None:
    """Append every nested string value inside ``obj`` to ``out`` for token estimation."""
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, dict):
        for val in obj.values():
            _collect_strings(val, out)
    elif isinstance(obj, list):
        for item in obj:
            _collect_strings(item, out)


def estimate_request_tokens(request_dict: dict[str, Any]) -> int:
    """Estimate input tokens across messages, tools, and response_format."""
    parts: list[str] = []
    _collect_strings(request_dict.get("messages"), parts)
    if request_dict.get("tools"):
        _collect_strings(request_dict.get("tools"), parts)
    if request_dict.get("response_format"):
        _collect_strings(request_dict.get("response_format"), parts)
    return estimate_text_tokens(" ".join(parts))


def estimate_output_tokens(text: str, tool_calls: list[dict[str, Any]] | None = None) -> int:
    """Estimate output tokens for generated text and any tool-call names/arguments."""
    total = estimate_text_tokens(text)
    if tool_calls:
        tc_parts: list[str] = []
        for tc in tool_calls:
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict):
                if fn.get("name"):
                    tc_parts.append(str(fn["name"]))
                if fn.get("arguments"):
                    tc_parts.append(str(fn["arguments"]))
        if tc_parts:
            total += estimate_text_tokens(" ".join(tc_parts))
    return total


def extract_plain_output(payload: dict[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """Extract assistant text and tool_calls from an OpenAI chat.completion payload."""
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", []
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        return "", []
    content = msg.get("content")
    text = content if isinstance(content, str) else ""
    tool_calls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
    return text, tool_calls


def resolve_usage(
    reported: Usage | None,
    *,
    request_dict: dict[str, Any],
    output_text: str,
    output_tool_calls: list[dict[str, Any]] | None = None,
    truncated: bool = False,
) -> tuple[Usage, bool]:
    """Determine final billable Usage and whether it was estimated.

    - Missing or all-zero provider usage -> estimate input and output tokens.
    - Truncated stream (disconnect, error, timeout) -> take max(reported, estimated)
      so we charge for the text received so far even if the provider sent no final usage.
    """
    has_reported = reported is not None and (
        reported.prompt_tokens > 0 or reported.completion_tokens > 0
    )

    if truncated:
        est_in = estimate_request_tokens(request_dict)
        est_out = estimate_output_tokens(output_text, output_tool_calls)
        rep_in = reported.prompt_tokens if reported is not None else 0
        rep_out = reported.completion_tokens if reported is not None else 0
        final_in = max(rep_in, est_in)
        final_out = max(rep_out, est_out)
        estimated = (not has_reported) or (final_in > rep_in) or (final_out > rep_out)
        return Usage(
            prompt_tokens=final_in,
            completion_tokens=final_out,
            total_tokens=final_in + final_out,
        ), estimated

    if has_reported and reported is not None:
        total = reported.prompt_tokens + reported.completion_tokens
        return Usage(
            prompt_tokens=reported.prompt_tokens,
            completion_tokens=reported.completion_tokens,
            total_tokens=total,
        ), False

    est_in = estimate_request_tokens(request_dict)
    est_out = estimate_output_tokens(output_text, output_tool_calls)
    return Usage(
        prompt_tokens=est_in,
        completion_tokens=est_out,
        total_tokens=est_in + est_out,
    ), True


def resolve_output_cap(request_dict: dict[str, Any]) -> tuple[int, bool]:
    """Return (output_cap_tokens, apply_default_upstream).

    If the client sent both max_tokens and max_completion_tokens, use the larger one.
    If neither was sent, use DEFAULT_OUTPUT_CAP (1024) and signal the caller to send
    max_tokens=1024 upstream so real usage cannot exceed the reservation.
    """
    mt = request_dict.get("max_tokens")
    mct = request_dict.get("max_completion_tokens")
    if mt is not None and mct is not None:
        return max(int(mt), int(mct)), False
    if mct is not None:
        return int(mct), False
    if mt is not None:
        return int(mt), False
    return DEFAULT_OUTPUT_CAP, True


def reserve_input_tokens_upper_bound(request_dict: dict[str, Any]) -> int:
    """Deliberate upper bound on input tokens: UTF-8 bytes of messages+tools+response_format + 200."""
    payload = {
        "messages": request_dict.get("messages") or [],
    }
    if request_dict.get("tools") is not None:
        payload["tools"] = request_dict["tools"]
    if request_dict.get("response_format") is not None:
        payload["response_format"] = request_dict["response_format"]
    raw_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return len(raw_bytes) + TEMPLATE_OVERHEAD_TOKENS


class StreamMeter:
    """Adds up what a provider stream has produced, so it can be charged correctly.

    ``text`` includes hidden reasoning, because providers bill for it as output.
    """

    def __init__(self) -> None:
        """Start with nothing received."""
        self._text_parts: list[str] = []
        self._tool_calls: dict[int, dict[str, str]] = {}
        self._reported: Usage | None = None

    @property
    def text(self) -> str:
        """Return all text received so far, including hidden reasoning."""
        return "".join(self._text_parts)

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        """Return the tool calls received so far, joined from their fragments."""
        return [{"function": call} for _, call in sorted(self._tool_calls.items())]

    def add(self, chunk: StreamChunk) -> None:
        """Count one chunk.

        Only the latest usage report is kept. Some providers send a running total with
        every chunk, so adding the reports together would charge too much.
        """
        if chunk.usage is not None:
            self._reported = chunk.usage
        for choice in chunk.data.get("choices") or []:
            delta = choice.get("delta") if isinstance(choice, dict) else None
            if not isinstance(delta, dict):
                continue
            for name in ("content", "reasoning", "reasoning_content"):
                if isinstance(delta.get(name), str):
                    self._text_parts.append(delta[name])
            for fragment in delta.get("tool_calls") or []:
                if isinstance(fragment, dict):
                    self._add_tool_fragment(fragment)

    def _add_tool_fragment(self, fragment: dict[str, Any]) -> None:
        """Join one piece of a tool call to the call with the same index."""
        call = self._tool_calls.setdefault(
            int(fragment.get("index") or 0), {"name": "", "arguments": ""}
        )
        function = fragment.get("function")
        if isinstance(function, dict):
            call["name"] = str(function.get("name") or call["name"])
            call["arguments"] += str(function.get("arguments") or "")

    def total_with_flag(self, request: dict[str, Any], *, truncated: bool) -> tuple[Usage, bool]:
        """Return ``(usage, usage_estimated)`` for charging and tracing."""
        return resolve_usage(
            self._reported,
            request_dict=request,
            output_text=self.text,
            output_tool_calls=self.tool_calls,
            truncated=truncated,
        )

    def total(self, request: dict[str, Any], *, truncated: bool) -> Usage:
        """Return the usage to charge. ``truncated`` means the stream did not finish."""
        usage, _ = self.total_with_flag(request, truncated=truncated)
        return usage
