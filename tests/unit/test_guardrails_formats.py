"""PII formats, log records, JSON edge cases and slow topic checks that are easy to get wrong."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import fakeredis.aioredis as fakeredis_aio
import pytest
from uvicorn.logging import AccessFormatter

from gateway.breaker import CircuitBreaker
from gateway.execution import CollectedCallResult, _answer_text
from gateway.guardrails.pii import redact_request
from gateway.guardrails.schema import (
    _validate_call,
    validate_client_response_format,
    validate_output,
)
from gateway.guardrails.topics import check_blocked_topics
from gateway.providers.base import CompletionResult, StreamChunk, Usage
from gateway.providers.mock import MockProviderAdapter
from shared.models import ModelConfig, get_model_registry
from shared.pii import redact_log_record, redact_text
from shared.schemas import APIError


@pytest.mark.parametrize(
    "text",
    [
        "Mobile:-9876543210",
        "Mob-9876543210",
        "Ph.9876543210",
        "No.9876543210",
        "call 9876543210-Ravi",
        "(+91) 98765 43210",
        "+91 (98765) 43210",
        "0091 9876543210",
        "98765\u00a043210",
        "98765\u201343210",
        "9876543210-9123456789",
        "\u09ef\u09ee\u09ed\u09ec\u09eb\u09ea\u09e9\u09e8\u09e7\u09e6",  # Bengali digits
        "Aadhaar no.2345 6789 0123",
        "Aadhaar-234567890123",
        "ravi@example.com-thanks",
    ],
)
def test_common_indian_formats_are_fully_redacted(text: str) -> None:
    redacted = redact_text(text)
    assert "[" in redacted
    assert not any(ch.isdigit() for ch in redacted)
    assert "@" not in redacted


@pytest.mark.parametrize(
    "text",
    [
        "TOM-9876543210",
        "ORDER-234567890123",
        "v1.9876543210",
        "tr_9876543210ab",
        "1798164560685",
        "25-12-2026",
        "2026-12-25 14:30",
        "\u20b91,499.00",
        "PIN 560001",
    ],
)
def test_codes_prices_and_dates_are_unchanged(text: str) -> None:
    assert redact_text(text) == text


def test_unknown_message_fields_and_argument_keys_are_redacted() -> None:
    call = {"id": "9876543210", "function": {"arguments": '{"9876543210": 1}'}}
    message = {"role": "assistant", "content": None, "note": "9876543210", "tool_calls": [call]}
    redacted, changed = redact_request({"messages": [message], "stop": ["9876543210"]})

    result = redacted["messages"][0]
    assert changed
    assert result["note"] == "[PHONE]"
    assert result["tool_calls"][0]["function"]["arguments"] == '{"[PHONE]": 1}'
    assert result["tool_calls"][0]["id"] == "9876543210"  # must still match its tool result
    assert redacted["stop"] == ["[PHONE]"]


def _redacted_record(msg: str, *args: object) -> logging.LogRecord:
    record = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, msg, args, None)
    redact_log_record(record)
    return record


def test_uvicorn_access_log_still_works_and_hides_personal_data() -> None:
    path = "/x?phone=9876543210"
    record = _redacted_record('%s - "%s %s HTTP/%s" %d', "1.2.3.4:5", "GET", path, "1.1", 200)
    line = AccessFormatter("%(client_addr)s %(request_line)s %(status_code)s").format(record)
    assert "/x?phone=[PHONE]" in line
    assert "200" in line


def test_personal_data_split_across_arguments_or_sent_as_a_number_is_hidden() -> None:
    assert _redacted_record("%s%s", "98765", "43210").getMessage() == "[PHONE]"
    assert _redacted_record("phone %d", 9876543210).getMessage() == "phone [PHONE]"


@pytest.mark.parametrize("text", ['{"a": NaN}', '{"a": Infinity}', "[" * 200_000])
def test_values_that_are_not_real_json_are_rejected(text: str) -> None:
    spec = validate_client_response_format({"type": "json_object"})
    assert spec is not None
    assert validate_output(text, spec).valid is False


@pytest.mark.asyncio
async def test_a_hanging_classifier_leaves_time_for_the_next_one() -> None:
    class HangingAdapter(MockProviderAdapter):
        async def complete(self, request: dict[str, Any], model: ModelConfig) -> CompletionResult:
            await asyncio.sleep(30)
            raise AssertionError("should have been cancelled")

    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    answer = '{"blocked": true, "topic_number": 1}'
    with pytest.raises(APIError) as exc_info:
        await check_blocked_topics(
            redacted_request={"messages": [{"role": "user", "content": "Who should I vote for?"}]},
            blocked_topics=["politics"],
            team_id=1,
            registry=get_model_registry(),
            adapters={
                "groq": HangingAdapter(provider_name="groq"),  # cheapest, so tried first
                "gemini": MockProviderAdapter(provider_name="gemini", reply_text=answer),
            },
            breaker=CircuitBreaker(redis),
            redis_client=redis,
            classifier_timeout_s=0.4,
        )
    assert exc_info.value.code == "blocked_topic"
    assert await redis.keys("cb:live:groq*") == []  # a short limit is not a provider failure
    await redis.aclose()


@pytest.mark.parametrize("streamed", [False, True])
def test_an_answer_cut_off_by_max_tokens_says_so(streamed: bool) -> None:
    spec = validate_client_response_format({"type": "json_object"})
    assert spec is not None
    body = {"choices": [{"finish_reason": "length"}]}
    result = CollectedCallResult(
        provider="groq",
        model="m",
        fallback=False,
        usage=Usage(1, 1, 2),
        output_text="",
        tool_calls=[],
        payload=None if streamed else body,
        buffered_chunks=[StreamChunk(data=body)] if streamed else None,
    )
    assert "max_tokens" in (_validate_call(result, spec).error_reason or "")


def test_hidden_reasoning_is_not_part_of_the_json_answer() -> None:
    deltas = [{"reasoning": "Need JSON."}, {"content": '{"a":'}, {"content": "1}"}, {}]
    chunks = [StreamChunk(data={"choices": [{"index": 0, "delta": delta}]}) for delta in deltas]
    chunks.append(StreamChunk(data={"choices": []}, is_usage_only=True, usage=Usage(1, 1, 2)))
    assert _answer_text(chunks) == '{"a":1}'
