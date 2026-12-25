"""Checks that each configured provider works by making one small real API call.

Uses real quota. API keys are never printed.

Usage:
    uv run python scripts/check_providers.py

Exit codes: 0 all passed, 1 at least one failed, 2 no keys configured.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

# Allow running directly via `python scripts/check_providers.py` without PYTHONPATH=.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shared.config import Settings, get_settings

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2026-10-21"
MAX_ERROR_MSG_LEN = 200


@dataclass
class CheckResult:
    """The outcome of one provider check. ``status`` is OK, FAIL or SKIPPED."""

    name: str
    status: str  # "OK", "FAIL", or "SKIPPED"
    detail: str
    latency_ms: int | None = None


def _extract_error_message(resp: httpx.Response, secrets: tuple[str, ...] = ()) -> str:
    """Extract a short provider error message (max 200 chars), redacting any known secrets."""
    raw = ""
    try:
        body = resp.json()
        if isinstance(body, list) and body:
            body = body[0]  # Gemini wraps its error object in a list.
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict) and err.get("message"):
                raw = str(err["message"])
            elif isinstance(err, str):
                raw = err
            elif body.get("message"):
                raw = str(body["message"])
            else:
                raw = resp.text
        else:
            raw = resp.text
    except ValueError:
        raw = resp.text

    cleaned = " ".join(raw.split())
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    if len(cleaned) > MAX_ERROR_MSG_LEN:
        return cleaned[: MAX_ERROR_MSG_LEN - 3] + "..."
    return cleaned


async def _run_safely(
    name: str,
    check_fn: Callable[[], Awaitable[CheckResult]],
) -> CheckResult:
    """Run one provider check, converting any network/parse error into FAIL without stopping."""
    start = time.perf_counter()
    try:
        return await check_fn()
    except Exception as exc:  # noqa: BLE001 - report class name only, never secrets/headers
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return CheckResult(name, "FAIL", f"error: {type(exc).__name__}", elapsed_ms)


async def check_gemini_chat(client: httpx.AsyncClient, api_key: str) -> CheckResult:
    """Verify one chat completion call on Gemini's OpenAI-compatible endpoint."""
    start = time.perf_counter()
    resp = await client.post(
        f"{GEMINI_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "gemini-3.5-flash-lite",
            "messages": [{"role": "user", "content": "Reply with OK"}],
            "max_tokens": 8,
            "reasoning_effort": "none",
        },
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    if resp.status_code == 200:
        data = resp.json()
        if not isinstance(data, dict) or not data.get("choices"):
            return CheckResult("gemini (chat)", "FAIL", "error: ValueError", elapsed_ms)
        model = data.get("model", "gemini-3.5-flash-lite")
        return CheckResult("gemini (chat)", "OK", f"HTTP 200, model={model}", elapsed_ms)
    msg = _extract_error_message(resp, (api_key,))
    detail = f"HTTP {resp.status_code}: {msg}" if msg else f"HTTP {resp.status_code}"
    return CheckResult("gemini (chat)", "FAIL", detail, elapsed_ms)


async def check_gemini_embeddings(client: httpx.AsyncClient, api_key: str) -> CheckResult:
    """Confirm gemini-embedding-001 supports dimensions=768 on the OpenAI-compatible endpoint."""
    start = time.perf_counter()
    resp = await client.post(
        f"{GEMINI_BASE_URL}/embeddings",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "gemini-embedding-001",
            "input": "tomato refund policy",
            "dimensions": 768,
        },
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    if resp.status_code == 200:
        vec = resp.json()["data"][0]["embedding"]
        if len(vec) == 768:
            return CheckResult("gemini (embeddings)", "OK", "HTTP 200, dim=768", elapsed_ms)
        return CheckResult(
            "gemini (embeddings)",
            "FAIL",
            f"HTTP 200 but got dim={len(vec)} (expected 768)",
            elapsed_ms,
        )
    msg = _extract_error_message(resp, (api_key,))
    detail = f"HTTP {resp.status_code}: {msg}" if msg else f"HTTP {resp.status_code}"
    return CheckResult("gemini (embeddings)", "FAIL", detail, elapsed_ms)


async def check_groq_chat(client: httpx.AsyncClient, api_key: str) -> CheckResult:
    """Verify one chat completion call on Groq's OpenAI-compatible endpoint."""
    start = time.perf_counter()
    resp = await client.post(
        f"{GROQ_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "openai/gpt-oss-20b",
            "messages": [{"role": "user", "content": "Reply with OK"}],
            "max_tokens": 8,
        },
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    if resp.status_code == 200:
        data = resp.json()
        if not isinstance(data, dict) or not data.get("choices"):
            return CheckResult("groq (chat)", "FAIL", "error: ValueError", elapsed_ms)
        model = data.get("model", "openai/gpt-oss-20b")
        return CheckResult("groq (chat)", "OK", f"HTTP 200, model={model}", elapsed_ms)
    msg = _extract_error_message(resp, (api_key,))
    detail = f"HTTP {resp.status_code}: {msg}" if msg else f"HTTP {resp.status_code}"
    return CheckResult("groq (chat)", "FAIL", detail, elapsed_ms)


async def check_openrouter_chat(client: httpx.AsyncClient, api_key: str) -> CheckResult:
    """Verify one chat completion call using OpenRouter's free model router."""
    start = time.perf_counter()
    resp = await client.post(
        f"{OPENROUTER_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": "openrouter/free",
            "messages": [{"role": "user", "content": "Reply with OK"}],
            # The chosen model may spend tokens on reasoning before it writes any text.
            "max_tokens": 512,
        },
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    if resp.status_code == 200:
        data = resp.json()
        if not isinstance(data, dict) or not data.get("choices"):
            return CheckResult("openrouter (chat)", "FAIL", "error: ValueError", elapsed_ms)
        # Shows which free model OpenRouter actually chose.
        model = data.get("model", "openrouter/free")
        return CheckResult("openrouter (chat)", "OK", f"HTTP 200, model={model}", elapsed_ms)
    msg = _extract_error_message(resp, (api_key,))
    detail = f"HTTP {resp.status_code}: {msg}" if msg else f"HTTP {resp.status_code}"
    return CheckResult("openrouter (chat)", "FAIL", detail, elapsed_ms)


async def check_anthropic_chat(client: httpx.AsyncClient, api_key: str) -> CheckResult:
    """Verify one Messages API call on Anthropic using the 2026-10-21 version header."""
    start = time.perf_counter()
    resp = await client.post(
        f"{ANTHROPIC_BASE_URL}/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
        },
        json={
            "model": "claude-haiku-5-5",
            "max_tokens": 16,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Reply with OK"}],
        },
    )
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    if resp.status_code == 200:
        data = resp.json()
        if not isinstance(data, dict) or not data.get("content"):
            return CheckResult("anthropic (messages)", "FAIL", "error: ValueError", elapsed_ms)
        model = data.get("model", "claude-haiku-5-5")
        return CheckResult("anthropic (messages)", "OK", f"HTTP 200, model={model}", elapsed_ms)
    msg = _extract_error_message(resp, (api_key,))
    detail = f"HTTP {resp.status_code}: {msg}" if msg else f"HTTP {resp.status_code}"
    return CheckResult("anthropic (messages)", "FAIL", detail, elapsed_ms)


async def run_checks(
    settings: Settings,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[CheckResult]:
    """Run checks for all providers that have an API key configured."""
    results: list[CheckResult] = []
    timeout = httpx.Timeout(connect=5.0, read=20.0, write=10.0, pool=5.0)

    async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
        if settings.gemini_api_key:
            key = settings.gemini_api_key.get_secret_value()
            results.append(
                await _run_safely("gemini (chat)", lambda: check_gemini_chat(client, key))
            )
            results.append(
                await _run_safely(
                    "gemini (embeddings)", lambda: check_gemini_embeddings(client, key)
                )
            )
        else:
            results.append(CheckResult("gemini", "SKIPPED", "set GEMINI_API_KEY in .env"))

        if settings.groq_api_key:
            key = settings.groq_api_key.get_secret_value()
            results.append(
                await _run_safely("groq (chat)", lambda: check_groq_chat(client, key))
            )
        else:
            results.append(CheckResult("groq", "SKIPPED", "set GROQ_API_KEY in .env"))

        if settings.anthropic_api_key:
            key = settings.anthropic_api_key.get_secret_value()
            results.append(
                await _run_safely(
                    "anthropic (messages)", lambda: check_anthropic_chat(client, key)
                )
            )
        else:
            results.append(CheckResult("anthropic", "SKIPPED", "set ANTHROPIC_API_KEY in .env"))

        if settings.openrouter_api_key:
            key = settings.openrouter_api_key.get_secret_value()
            results.append(
                await _run_safely(
                    "openrouter (chat)", lambda: check_openrouter_chat(client, key)
                )
            )
        else:
            results.append(
                CheckResult("openrouter", "SKIPPED", "set OPENROUTER_API_KEY in .env")
            )

    return results


def format_results(results: list[CheckResult]) -> str:
    """Format check results into printable lines (never contains keys or headers)."""
    lines: list[str] = []
    for res in results:
        latency = f" ({res.latency_ms} ms)" if res.latency_ms is not None else ""
        lines.append(f"[{res.status:7}] {res.name}: {res.detail}{latency}")
    return "\n".join(lines)


def main() -> int:
    """Run the checks, print the results and return the exit code."""
    settings = get_settings()
    results = asyncio.run(run_checks(settings))
    print(format_results(results))

    any_failed = any(r.status == "FAIL" for r in results)
    any_ok = any(r.status == "OK" for r in results)
    if any_failed:
        return 1
    if not any_ok:
        print(
            "No provider keys configured yet. Fill at least one *_API_KEY in .env."
        )
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
