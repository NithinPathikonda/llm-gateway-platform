"""Milestone 4 tests: PII redaction, tool JSON arguments, logging filter, and linear-time perf."""

from __future__ import annotations

import copy
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

import fakeredis.aioredis as fakeredis_aio
import httpx
import pytest

from control.app import create_control_app
from gateway.app import create_app
from gateway.breaker import CircuitBreaker
from gateway.budget import BudgetManager
from gateway.guardrails.pii import (
    PIIRedactionFilter,
    install_pii_logging_filter,
    redact_request,
    redact_text,
)
from gateway.limits import RateLimiter
from gateway.providers.base import (
    CompletionResult,
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    Usage,
)
from gateway.providers.mock import MockProviderAdapter
from shared.config import Settings
from shared.models import ModelConfig, get_model_registry
from shared.security import hash_api_key

TEST_KEY = "tom_m4_pii_key"


class _FakeDB:
    def __init__(self, row: dict[str, Any]) -> None:
        self._row = row

    @asynccontextmanager
    async def acquire(self):
        row = self._row

        class _Conn:
            async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
                if "FROM traces" in query:
                    return {"total_inr": 0, "total_tok": 0}
                if args and args[0] == hash_api_key(TEST_KEY):
                    return row
                return None

        yield _Conn()


def _key_row(blocked_topics: list[str] | None = None) -> dict[str, Any]:
    return {
        "key_id": 10,
        "team_id": 10,
        "rpm": 60,
        "revoked_at": None,
        "team_name": "pii-team",
        "budget_micro_inr": 20_000_000,
        "token_budget": None,
        "blocked_topics": blocked_topics or [],
        "cache_enabled": False,
        "cache_threshold": 0.90,
        "cache_ttl_s": 3600,
        "default_route_id": 1,
        "routes": [{"id": 1, "name": "default", "policy": "cheapest", "allowed_models": None}],
    }


class _SequenceAdapter(ProviderAdapter):
    """Records every request and returns a sequence of responses."""

    def __init__(self, provider_name: str, replies: list[str]) -> None:
        self.provider_name = provider_name
        self._replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def complete(self, request: dict[str, Any], model: ModelConfig) -> CompletionResult:
        self.calls.append({"mode": "complete", "request": copy.deepcopy(request), "model": model.id})
        reply = self._replies.pop(0) if self._replies else "{}"
        usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        return CompletionResult(
            payload={
                "id": "chatcmpl-seq",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model.id,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
            usage=usage,
            provider=self.provider_name,
            model=model.id,
        )

    async def stream(self, request: dict[str, Any], model: ModelConfig):
        self.calls.append({"mode": "stream", "request": copy.deepcopy(request), "model": model.id})
        reply = self._replies.pop(0) if self._replies else "ok"
        yield StreamChunk(
            data={
                "id": "chatcmpl-seq",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model.id,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": reply}, "finish_reason": None}],
            }
        )
        yield StreamChunk(
            data={
                "id": "chatcmpl-seq",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model.id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )


def test_pii_formats_hindi_digits_and_must_not_change() -> None:
    # Emails
    assert redact_text("Contact aarav.sharma+1@tomato.co.in.") == "Contact [EMAIL]."
    assert redact_text("mailto:test_user99@sub.example.org") == "mailto:[EMAIL]"

    # PAN (any case + Hindi digits)
    assert redact_text("PAN is ABCDE1234F and abcde5678z.") == "PAN is [PAN] and [PAN]."
    assert redact_text("पैन ABCDE१२३४F है") == "पैन [PAN] है"

    # Aadhaar (ungrouped, spaces, hyphens, Devanagari, full-width; no checksum required)
    assert redact_text("Aadhaar 234567890123") == "Aadhaar [AADHAAR]"
    assert redact_text("Aadhaar 2345 6789 0123.") == "Aadhaar [AADHAAR]."
    assert redact_text("Aadhaar 9876-5432-1098") == "Aadhaar [AADHAAR]"
    assert redact_text("आधार २३४५ ६७८९ ०१२३ है") == "आधार [AADHAAR] है"
    assert redact_text("ID ２３４５ ６７８９ ０１２３") == "ID [AADHAAR]"

    # Indian mobile phones (10 digits starting 6-9, optional +91, 91, 0, spaces/hyphens, Hindi/full-width)
    for phone in (
        "9876543210",
        "61234 56789",
        "71234-56789",
        "+919876543210",
        "+91 98765 43210",
        "+91-81234-56789",
        "91 9876543210",
        "91-98765-43210",
        "09876543210",
        "0 98765 43210",
        "0-98765-43210",
        "९८७६५४३२१०",
        "+९१ ९८७६५ ४३२१०",
        "９８７６５４３２１０",
    ):
        assert redact_text(f"Call {phone} now") == "Call [PHONE] now", f"Failed for {phone}"

    # Must NOT change: order IDs, prices, dates, 13-digit timestamps, 6-digit PINs, embedded tokens
    unchanged_cases = [
        "Order TOM-1001 is ready",
        "Order code TOM-9876543210 shipped",
        "Total is ₹1,499.00 inclusive of tax",
        "Date: 2026-12-25 and 25/12/2026",
        "Timestamp 1735094400000 ms",
        "PIN code 560001 Bengaluru",
        "Embedded word XABCDE1234FY should stay",
        "Invalid mobile 5123456789 stays",
        "12-digit starting with 1: 123456789012 stays",
    ]
    for text in unchanged_cases:
        assert redact_text(text) == text, f"Unexpectedly changed: {text}"


def test_tool_arguments_valid_json_and_caller_not_mutated() -> None:
    original = {
        "messages": [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_9876543210_abc",
                        "type": "function",
                        "extra_content": {"google": {"thought_signature": "sig_9876543210"}},
                        "function": {
                            "name": "lookup_customer",
                            "arguments": json.dumps(
                                {
                                    "phone_num": 9876543210,
                                    "aadhaar_num": 234567890123,
                                    "pin": 560001,
                                    "active": True,
                                    "nested": {
                                        "email": "ravi@example.com",
                                        "pan": "ABCDE1234F",
                                        "phones": [9876543210, "+91 81234 56789"],
                                        "order_id": "TOM-9876543210",
                                    },
                                }
                            ),
                        },
                    },
                    {
                        "id": "call_bad_json",
                        "type": "function",
                        "function": {
                            "name": "broken_tool",
                            "arguments": "{not json phone=9876543210 email=a@b.com",
                        },
                    },
                ],
            }
        ]
    }
    snapshot = copy.deepcopy(original)
    redacted, changed = redact_request(original)

    assert changed is True
    # Original object must be completely untouched.
    assert original == snapshot

    tc0 = redacted["messages"][0]["tool_calls"][0]
    # Preserved fields
    assert tc0["id"] == "call_9876543210_abc"
    assert tc0["function"]["name"] == "lookup_customer"
    assert tc0["extra_content"]["google"]["thought_signature"] == "sig_9876543210"

    parsed_args = json.loads(tc0["function"]["arguments"])
    assert parsed_args["phone_num"] == "[PHONE]"
    assert parsed_args["aadhaar_num"] == "[AADHAAR]"
    assert parsed_args["pin"] == 560001
    assert parsed_args["active"] is True
    assert parsed_args["nested"]["email"] == "[EMAIL]"
    assert parsed_args["nested"]["pan"] == "[PAN]"
    assert parsed_args["nested"]["phones"] == ["[PHONE]", "[PHONE]"]
    assert parsed_args["nested"]["order_id"] == "TOM-9876543210"

    # Invalid JSON falls back to plain-text redaction
    tc1_args = redacted["messages"][0]["tool_calls"][1]["function"]["arguments"]
    assert "[PHONE]" in tc1_args and "[EMAIL]" in tc1_args
    assert "9876543210" not in tc1_args and "a@b.com" not in tc1_args


@pytest.mark.asyncio
async def test_pii_redacted_across_every_covered_place_and_flow() -> None:
    secrets = [
        "sys.owner@example.com",
        "dev.owner@example.com",
        "ABCDE1234F",
        "2345 6789 0123",
        "9876543210",
        "8123456789",
        "tool.res@example.com",
        "tool.desc@example.com",
        "schema.desc@example.com",
        "name.user@example.com",
    ]
    payload: dict[str, Any] = {
        "model": "auto",
        "messages": [
            {"role": "system", "content": "System owner sys.owner@example.com"},
            {"role": "developer", "content": "Developer dev.owner@example.com"},
            {
                "role": "user",
                "name": "name.user@example.com",
                "content": [
                    {"type": "text", "text": "PAN ABCDE1234F Aadhaar 2345 6789 0123"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,9876543210"}},
                ],
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_keep_id_9876543210",
                        "type": "function",
                        "extra_content": {"google": {"thought_signature": "ts_9876543210"}},
                        "function": {
                            "name": "get_order",
                            "arguments": json.dumps({"phone": 9876543210, "alt": "8123456789"}),
                        },
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_keep_id_9876543210", "content": "Sent to tool.res@example.com"},
            {"role": "user", "content": "Please check my order TOM-1001"},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_order",
                    "description": "Contact tool.desc@example.com for help",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string", "description": "Order ID"}
                        },
                    },
                },
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "order_reply",
                "description": "Schema owner schema.desc@example.com",
                "schema": {
                    "type": "object",
                    "properties": {"status": {"type": "string"}},
                    "required": ["status"],
                },
            },
        },
    }

    def assert_no_pii_in_captured(captured_req: dict[str, Any]) -> None:
        # Remove intentionally preserved fields before scanning serialized request.
        cleaned = copy.deepcopy(captured_req)
        for msg in cleaned.get("messages", []):
            if isinstance(msg.get("content"), list):
                for part in msg["content"]:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        assert part["image_url"]["url"] == "data:image/png;base64,9876543210"
                        part["image_url"]["url"] = "IMAGE_OK"
            if msg.get("tool_call_id"):
                assert msg["tool_call_id"] == "call_keep_id_9876543210"
                msg["tool_call_id"] = "ID_OK"
            for tc in msg.get("tool_calls") or []:
                assert tc["id"] == "call_keep_id_9876543210"
                assert tc["function"]["name"] == "get_order"
                assert tc["extra_content"]["google"]["thought_signature"] == "ts_9876543210"
                tc["id"] = "ID_OK"
                tc["extra_content"] = "SIG_OK"
        dumped = json.dumps(cleaned, ensure_ascii=False)
        for secret in secrets:
            assert secret not in dumped, f"Leaked PII {secret!r} in provider request!"

    # 1. Plain + Topic classifier + Schema repair (first reply invalid JSON, second valid)
    redis = fakeredis_aio.FakeRedis(decode_responses=True)
    # Call order on groq: (1) classifier -> allowed, (2) main call -> bad JSON, (3) repair -> valid JSON
    groq = _SequenceAdapter(
        "groq",
        [
            '{"blocked": false, "topic_number": null}',
            "not valid json",
            '{"status": "ok"}',
        ],
    )
    app = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row(blocked_topics=["gambling"])),
        redis_client=redis,
        providers={"groq": groq},
        model_registry=get_model_registry(),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json=payload,
            )
            assert resp.status_code == 200
            assert len(groq.calls) == 3  # classifier + initial + repair
            # Classifier call
            clf_dump = json.dumps(groq.calls[0]["request"], ensure_ascii=False)
            for secret in secrets:
                assert secret not in clf_dump
            # Main call and repair call
            assert_no_pii_in_captured(groq.calls[1]["request"])
            assert_no_pii_in_captured(groq.calls[2]["request"])

    # 2. Streaming + Fallback (groq fails -> gemini succeeds)
    redis2 = fakeredis_aio.FakeRedis(decode_responses=True)
    groq_fail = MockProviderAdapter(
        provider_name="groq",
        error_before_first_chunk=ProviderError("server_error", provider="groq", status=500, message="boom"),
    )
    gemini_ok = _SequenceAdapter("gemini", ['{"status": "streamed"}'])
    app2 = create_app(
        settings=Settings(free_tier_only=True),
        db_pool=_FakeDB(_key_row()),
        redis_client=redis2,
        providers={"groq": groq_fail, "gemini": gemini_ok},
        model_registry=get_model_registry(),
    )
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://test"
        ) as client:
            stream_payload = copy.deepcopy(payload)
            stream_payload["stream"] = True
            resp = await client.post(
                "/v1/chat/completions",
                headers={"Authorization": f"Bearer {TEST_KEY}"},
                json=stream_payload,
            )
            assert resp.status_code == 200
            assert len(gemini_ok.calls) == 1
            assert_no_pii_in_captured(gemini_ok.calls[0]["request"])


def test_logging_filter_redacts_messages_args_exceptions_uvicorn_and_future_loggers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Ensure both gateway and control install the filter cleanly.
    create_app(settings=Settings(free_tier_only=True))
    create_control_app(settings=Settings(free_tier_only=True))
    install_pii_logging_filter()

    # Verify filter works directly on a LogRecord as well.
    rec = logging.LogRecord(
        name="direct",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Phone %s email %s",
        args=("9876543210", "alice@example.com"),
        exc_info=None,
    )
    assert PIIRedactionFilter().filter(rec) is True
    assert "9876543210" not in rec.getMessage()
    assert "alice@example.com" not in rec.getMessage()

    with caplog.at_level(logging.INFO):
        # Uvicorn logger
        logging.getLogger("uvicorn.error").warning(
            "User %s called from +91 98765 43210", "bob@example.com"
        )
        # Logger created AFTER installation
        later_logger = logging.getLogger("brand.new.runtime.logger.m4")
        later_logger.info("PAN ABCDE1234F Aadhaar 2345 6789 0123")
        try:
            raise RuntimeError("Crash for user charlie@example.com phone 9876543210")
        except RuntimeError:
            later_logger.exception("Unhandled failure for %s", "ABCDE1234F")

    for leaked in ("bob@example.com", "98765 43210", "9876543210", "ABCDE1234F", "2345 6789 0123", "charlie@example.com"):
        assert leaked not in caplog.text
    assert "[EMAIL]" in caplog.text
    assert "[PHONE]" in caplog.text
    assert "[PAN]" in caplog.text
    assert "[AADHAAR]" in caplog.text


def test_card_numbers_are_redacted_and_other_long_numbers_are_kept() -> None:
    for card in (
        "4111111111111111",
        "4111 1111 1111 1111",
        "4111-1111-1111-1111",
        "3782 822463 10005",
        "6521111111111110",
        "४१११ ११११ ११११ ११११",
    ):
        assert redact_text(f"Card {card}, thanks") == "Card [CARD], thanks", card
    assert redact_text("4111 1111 1111 1111 12/27 123") == "[CARD] 12/27 123"
    assert redact_text("ref 2345 4111 1111 1111 1111") == "ref 2345 [CARD]"
    assert redact_text("card-4111111111111111") == "card-[CARD]"
    for text in ("Txn 4111111111111112", "TOM-4111111111111111", "id tr_4111111111111111"):
        assert redact_text(text) == text


def test_upi_ids_are_redacted_and_other_uses_of_at_are_kept() -> None:
    for upi in ("ravi@okaxis", "ravi.k-1@ybl", "9876543210@paytm", "RAVI@OKHDFCBANK"):
        assert redact_text(f"Pay {upi}.") == "Pay [UPI].", upi
    assert redact_text("ravi@okaxis.com") == "[EMAIL]"
    for text in ("meet @ 5pm", "root@localhost", "follow @tomato", "2 pizza@200"):
        assert redact_text(text) == text


def test_pii_redaction_200kb_awkward_input_is_fast() -> None:
    # 200 KB of awkward inputs designed to trigger backtracking in naive regexes.
    awkward = (
        ("a" * 40_000)
        + ("a.b.c@" * 6_000)
        + ("9-9-9-" * 6_000)
        + ("9 9 9 9 9 9 9 9 9 x " * 2_000)
        + ("२३४५-६७८९-०१२x " * 2_000)
        + " end 9876543210"
    )
    assert len(awkward.encode("utf-8")) >= 200_000

    start = time.perf_counter()
    out = redact_text(awkward)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert out.endswith(" end [PHONE]")
    assert elapsed_ms < 200.0, f"PII redaction took {elapsed_ms:.1f} ms (limit 200 ms)"
