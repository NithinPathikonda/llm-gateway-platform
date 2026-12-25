"""Unit tests for scripts/check_providers.py using httpx.MockTransport."""

from __future__ import annotations

import httpx
import pytest

from scripts.check_providers import MAX_ERROR_MSG_LEN, format_results, run_checks
from shared.config import Settings

FAKE_GEMINI_KEY = "gem_test_secret_key_111"
FAKE_GROQ_KEY = "gsk_test_secret_key_222"
FAKE_ANTHROPIC_KEY = "sk-ant-test-secret-key-333"


def _all_keys_settings() -> Settings:
    return Settings(
        free_tier_only=False,
        gemini_api_key=FAKE_GEMINI_KEY,
        groq_api_key=FAKE_GROQ_KEY,
        anthropic_api_key=FAKE_ANTHROPIC_KEY,
    )


@pytest.mark.asyncio
async def test_timeout_on_one_provider_continues_to_others() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "generativelanguage.googleapis.com" in url and url.endswith("/chat/completions"):
            raise httpx.ReadTimeout("timed out waiting for gemini")
        if "generativelanguage.googleapis.com" in url and url.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"embedding": [0.1] * 768}]})
        if "api.groq.com" in url:
            return httpx.Response(
                200,
                json={"model": "openai/gpt-oss-20b", "choices": [{"message": {"content": "OK"}}]},
            )
        if "api.anthropic.com" in url:
            return httpx.Response(
                200,
                json={"model": "claude-haiku-5-5", "content": [{"type": "text", "text": "OK"}]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    results = await run_checks(_all_keys_settings(), transport=httpx.MockTransport(handler))
    by_name = {r.name: r for r in results}

    assert by_name["gemini (chat)"].status == "FAIL"
    assert "ReadTimeout" in by_name["gemini (chat)"].detail
    assert by_name["gemini (embeddings)"].status == "OK"
    assert by_name["groq (chat)"].status == "OK"
    assert by_name["anthropic (messages)"].status == "OK"

    output = format_results(results)
    for secret in (FAKE_GEMINI_KEY, FAKE_GROQ_KEY, FAKE_ANTHROPIC_KEY):
        assert secret not in output


@pytest.mark.asyncio
async def test_http_401_shows_short_provider_message_and_redacts_keys() -> None:
    long_msg = "Invalid API key provided: " + FAKE_GROQ_KEY + " " + ("x" * 300)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "generativelanguage.googleapis.com" in url and url.endswith("/chat/completions"):
            return httpx.Response(
                401,
                json={"error": {"message": "API key not valid. Please pass a valid API key."}},
            )
        if "generativelanguage.googleapis.com" in url and url.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"embedding": [0.1] * 768}]})
        if "api.groq.com" in url:
            return httpx.Response(401, json={"error": {"message": long_msg}})
        if "api.anthropic.com" in url:
            return httpx.Response(
                401,
                json={"error": {"type": "authentication_error", "message": "invalid x-api-key"}},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    results = await run_checks(_all_keys_settings(), transport=httpx.MockTransport(handler))
    by_name = {r.name: r for r in results}

    assert by_name["gemini (chat)"].status == "FAIL"
    assert "HTTP 401" in by_name["gemini (chat)"].detail
    assert "API key not valid" in by_name["gemini (chat)"].detail

    assert by_name["groq (chat)"].status == "FAIL"
    assert "HTTP 401" in by_name["groq (chat)"].detail
    groq_msg = by_name["groq (chat)"].detail.split("HTTP 401: ", 1)[1]
    assert len(groq_msg) <= MAX_ERROR_MSG_LEN

    assert by_name["anthropic (messages)"].status == "FAIL"
    assert "invalid x-api-key" in by_name["anthropic (messages)"].detail

    output = format_results(results)
    for secret in (FAKE_GEMINI_KEY, FAKE_GROQ_KEY, FAKE_ANTHROPIC_KEY):
        assert secret not in output


@pytest.mark.asyncio
async def test_unexpected_body_and_connect_error_fail_cleanly_without_stopping() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "generativelanguage.googleapis.com" in url and url.endswith("/chat/completions"):
            return httpx.Response(200, text="not-json-at-all")
        if "generativelanguage.googleapis.com" in url and url.endswith("/embeddings"):
            return httpx.Response(200, json={"unexpected": "shape"})
        if "api.groq.com" in url:
            raise httpx.ConnectError(f"connection refused with key {FAKE_GROQ_KEY}")
        if "api.anthropic.com" in url:
            return httpx.Response(
                200,
                json={"model": "claude-haiku-5-5", "content": [{"type": "text", "text": "OK"}]},
            )
        raise AssertionError(f"Unexpected URL: {url}")

    results = await run_checks(_all_keys_settings(), transport=httpx.MockTransport(handler))
    by_name = {r.name: r for r in results}

    assert by_name["gemini (chat)"].status == "FAIL"
    assert "JSONDecodeError" in by_name["gemini (chat)"].detail

    assert by_name["gemini (embeddings)"].status == "FAIL"
    assert "KeyError" in by_name["gemini (embeddings)"].detail

    assert by_name["groq (chat)"].status == "FAIL"
    assert "ConnectError" in by_name["groq (chat)"].detail

    assert by_name["anthropic (messages)"].status == "OK"

    output = format_results(results)
    for secret in (FAKE_GEMINI_KEY, FAKE_GROQ_KEY, FAKE_ANTHROPIC_KEY):
        assert secret not in output
