"""The interface every LLM provider adapter follows, and the helpers they share.

An adapter accepts an OpenAI-style request and returns OpenAI-style results, so the
rest of the gateway does not need to know which provider was used.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass
from http.cookiejar import Cookie, CookieJar, DefaultCookiePolicy
from typing import Any
from urllib.request import Request as UrllibRequest

import httpx

from shared.models import ModelConfig

# Timeouts: connect 3 s, first token 10 s, between chunks 20 s, total 90 s.
CONNECT_TIMEOUT_S = 3.0
FIRST_TOKEN_TIMEOUT_S = 10.0
BETWEEN_CHUNKS_TIMEOUT_S = 20.0
TOTAL_TIMEOUT_S = 90.0
MAX_HTTP_CONNECTIONS = 500

# Non-streaming calls allow up to 90 s total read time; streams keep 20 s between chunks.
NON_STREAMING_TIMEOUT = httpx.Timeout(
    connect=CONNECT_TIMEOUT_S,
    read=TOTAL_TIMEOUT_S,
    write=10.0,
    pool=5.0,
)


class NoCookiesPolicy(DefaultCookiePolicy):
    """Cookie policy that refuses to store ``Set-Cookie`` or attach jar cookies.

    Shared HTTP clients talk on behalf of many unrelated callers, so retaining any
    upstream cookie in a client jar could leak state across tenants or visitors.
    """

    def set_ok(self, cookie: Cookie, request: UrllibRequest) -> bool:
        """Never store cookies received in upstream ``Set-Cookie`` headers."""
        return False

    def return_ok(self, cookie: Cookie, request: UrllibRequest) -> bool:
        """Never attach stored cookies from the jar to outgoing requests."""
        return False


def disable_client_cookies(client: httpx.AsyncClient) -> httpx.AsyncClient:
    """Enforce ``NoCookiesPolicy`` and clear any existing jar entries on ``client``."""
    client.cookies.jar.set_policy(NoCookiesPolicy())
    client.cookies.jar.clear()
    return client


def create_provider_http_client(
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Create the HTTP client shared by all provider and embedding calls.

    Sharing one client reuses open connections, which avoids a new TLS handshake on
    every request. Cookie storage is disabled so upstream ``Set-Cookie`` headers are
    never retained. Tests can pass a fake ``transport`` to avoid the network.
    """
    return httpx.AsyncClient(
        cookies=CookieJar(policy=NoCookiesPolicy()),
        limits=httpx.Limits(
            max_connections=MAX_HTTP_CONNECTIONS,
            max_keepalive_connections=100,
        ),
        timeout=httpx.Timeout(
            connect=CONNECT_TIMEOUT_S,
            read=BETWEEN_CHUNKS_TIMEOUT_S,
            write=10.0,
            pool=5.0,
        ),
        transport=transport,
    )


class ProviderError(Exception):
    """A provider failure, described the same way for every provider.

    ``kind`` is one of:
        rate_limit    HTTP 429
        auth          HTTP 401 or 403: our key was rejected
        server_error  HTTP 5xx, or a response we could not understand
        bad_request   The request itself is invalid
        timeout       The provider was too slow
        connection    The provider could not be reached
        stream_error  The stream broke or ended early
    """

    def __init__(
        self,
        kind: str,
        *,
        provider: str,
        status: int | None = None,
        retry_after: float | None = None,
        message: str = "Upstream provider error",
        failed_generation: str | None = None,
    ) -> None:
        """Record what failed. ``retry_after`` is the provider's suggested wait in seconds."""
        super().__init__(message)
        self.kind = kind
        self.provider = provider
        self.status = status
        self.retry_after = retry_after
        self.message = message
        self.failed_generation = failed_generation


@dataclass
class Usage:
    """Token counts reported by the provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class CompletionResult:
    """A finished, non-streaming answer. ``payload`` is the OpenAI-style response body."""

    payload: dict[str, Any]
    usage: Usage
    provider: str
    model: str


@dataclass
class StreamChunk:
    """One piece of a streaming answer. ``data`` is an OpenAI-style chunk.

    ``is_usage_only`` marks the final chunk, which has token counts but no text.
    """

    data: dict[str, Any]
    is_usage_only: bool = False
    usage: Usage | None = None


def chunk_has_content(chunk: StreamChunk) -> bool:
    """Return True if a chunk contains text, a tool call or a finish reason.

    Providers often start with an empty chunk that only says ``role: assistant``. That
    does not count, because the provider could still fail before answering.
    """
    choices = chunk.data.get("choices")
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            continue
        if choice.get("finish_reason") is not None:
            return True
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            continue
        if delta.get("content"):
            return True
        if delta.get("tool_calls"):
            return True
    return False


def parse_retry_after(headers: httpx.Headers) -> float | None:
    """Return the Retry-After header in seconds, or None if it is missing or a date."""
    raw = headers.get("retry-after")
    if not raw:
        return None
    try:
        return max(0.0, float(raw.strip()))
    except ValueError:
        return None


def classify_http_status(status: int) -> str:
    """Convert a provider's HTTP error status into a ``ProviderError.kind``.

    - 429 -> rate_limit
    - 401, 403 -> auth (fallback without retry, counts in breaker)
    - 408 -> timeout (fallback without retry, counts in breaker)
    - 402, 404 -> provider_error (fallback without retry, counts in breaker)
    - 5xx, 529 -> server_error (retry + fallback, counts in breaker)
    - 400, 422, other 4xx -> bad_request (return to client, no retry/fallback, not counted)
    """
    if status == 429:
        return "rate_limit"
    if status in (401, 403):
        return "auth"
    if status == 408:
        return "timeout"
    if status in (402, 404):
        return "provider_error"
    if status >= 500 or status == 529:
        return "server_error"
    return "bad_request"


def safe_error_snippet(resp: httpx.Response, api_key: str | None = None) -> str:
    """Return a provider's error message, shortened to 200 characters.

    Our API key is removed first, in case the provider repeated it in the message.
    """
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
    if api_key:
        cleaned = cleaned.replace(api_key, "[REDACTED]")
    if len(cleaned) > 200:
        return cleaned[:197] + "..."
    return cleaned or f"HTTP {resp.status_code}"


class ProviderAdapter(ABC):
    """Base class for provider adapters. Subclasses implement ``complete`` and ``stream``."""

    provider_name: str

    @abstractmethod
    async def complete(
        self,
        request: dict[str, Any],
        model: ModelConfig,
    ) -> CompletionResult:
        """Send a request and wait for the whole answer.

        Raises:
            ProviderError: If the provider fails or returns an invalid response.
        """

    @abstractmethod
    def stream(
        self,
        request: dict[str, Any],
        model: ModelConfig,
    ) -> AsyncIterator[StreamChunk]:
        """Send a request and yield the answer piece by piece.

        Raises:
            ProviderError: At any point, including after some chunks were already sent.
        """
