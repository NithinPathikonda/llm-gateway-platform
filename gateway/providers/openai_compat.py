"""Adapter for providers that copy OpenAI's API: Gemini, Groq and OpenRouter.

Requests and responses are already in the right format, so most of this file deals
with timeouts, invalid responses and broken streams.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.providers.base import (
    BETWEEN_CHUNKS_TIMEOUT_S,
    FIRST_TOKEN_TIMEOUT_S,
    NON_STREAMING_TIMEOUT,
    TOTAL_TIMEOUT_S,
    CompletionResult,
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    Usage,
    chunk_has_content,
    classify_http_status,
    parse_retry_after,
    safe_error_snippet,
)
from shared.models import ModelConfig

# Only forward OpenAI parameters accepted by all our OpenAI-compatible endpoints.
ALLOWED_UPSTREAM_PARAMS = (
    "messages",
    "max_tokens",
    "max_completion_tokens",
    "temperature",
    "top_p",
    "stop",
    "tools",
    "tool_choice",
    "response_format",
)


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rename the newer ``developer`` role to ``system``, which all these providers accept."""
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "developer":
            normalized.append({**msg, "role": "system"})
        else:
            normalized.append(msg)
    return normalized


class OpenAICompatAdapter(ProviderAdapter):
    """Calls one provider's /chat/completions endpoint."""

    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        api_key: str,
        http_client: httpx.AsyncClient,
        first_token_timeout_s: float = FIRST_TOKEN_TIMEOUT_S,
    ) -> None:
        """Store the provider's address and key. The HTTP client is shared, not owned."""
        self.provider_name = provider_name
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._client = http_client
        self._first_token_timeout_s = first_token_timeout_s

    def _headers(self) -> dict[str, str]:
        """Return the request headers. They contain the API key, so never log them."""
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def build_payload(
        self,
        request: dict[str, Any],
        model: ModelConfig,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """Build the request body to send to the provider.

        Copies only the parameters in ALLOWED_UPSTREAM_PARAMS, because a provider may reject
        ones it does not know. Then adds the model's ``extra_params`` from models.yaml.
        Streams always request token usage, which we need for cost tracking.
        """
        payload: dict[str, Any] = {"model": model.id, "stream": stream}
        for key in ALLOWED_UPSTREAM_PARAMS:
            if key in request and request[key] is not None:
                if key == "messages":
                    payload[key] = _normalize_messages(request[key])
                else:
                    payload[key] = request[key]

        # Apply model-specific defaults from models.yaml (e.g. reasoning_effort: "none").
        for key, value in model.extra_params.items():
            payload.setdefault(key, value)

        if stream:
            # Always request upstream usage for accounting; only forward if client asked.
            payload["stream_options"] = {"include_usage": True}

        return payload

    async def complete(
        self,
        request: dict[str, Any],
        model: ModelConfig,
    ) -> CompletionResult:
        """Send a request and return the whole answer.

        A 200 response is still checked: invalid JSON or missing choices counts as a provider
        failure and is not passed on to the client.

        Raises:
            ProviderError: On a timeout, connection failure, error status or invalid body.
        """
        payload = self.build_payload(request, model, stream=False)
        url = f"{self._base_url}/chat/completions"

        try:
            async with asyncio.timeout(TOTAL_TIMEOUT_S):
                resp = await self._client.post(
                    url,
                    headers=self._headers(),
                    json=payload,
                    timeout=NON_STREAMING_TIMEOUT,
                )
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ProviderError(
                "timeout",
                provider=self.provider_name,
                message=f"{self.provider_name} request timed out",
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                "connection",
                provider=self.provider_name,
                message=f"{self.provider_name} connection error: {type(exc).__name__}",
            ) from exc

        if resp.status_code != 200:
            raise ProviderError(
                classify_http_status(resp.status_code),
                provider=self.provider_name,
                status=resp.status_code,
                retry_after=parse_retry_after(resp.headers),
                message=safe_error_snippet(resp, self._api_key),
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                "server_error",
                provider=self.provider_name,
                status=resp.status_code,
                message=f"{self.provider_name} returned invalid JSON",
            ) from exc

        if not isinstance(data, dict):
            raise ProviderError(
                "server_error",
                provider=self.provider_name,
                status=resp.status_code,
                message=f"{self.provider_name} returned non-object JSON body",
            )
        choices = data.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) == 0
            or not isinstance(choices[0], dict)
            or not isinstance(choices[0].get("message"), dict)
        ):
            raise ProviderError(
                "server_error",
                provider=self.provider_name,
                status=resp.status_code,
                message=f"{self.provider_name} returned missing or empty choices",
            )

        usage_dict = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        usage = Usage(
            prompt_tokens=int(usage_dict.get("prompt_tokens") or 0),
            completion_tokens=int(usage_dict.get("completion_tokens") or 0),
            total_tokens=int(usage_dict.get("total_tokens") or 0),
        )
        return CompletionResult(
            payload=data,
            usage=usage,
            provider=self.provider_name,
            model=model.id,
        )

    async def stream(
        self,
        request: dict[str, Any],
        model: ModelConfig,
    ) -> AsyncIterator[StreamChunk]:
        """Send a request and yield chunks as the provider produces them.

        Three time limits apply: 10 seconds to the first real content, 20 seconds between
        later lines, and 90 seconds in total. Empty chunks do not extend the first limit, so
        a provider cannot stall by sending keep-alive messages.

        The stream must include both a finish reason and ``[DONE]``. Otherwise it was cut off
        and is reported as an error, so a partial answer never looks complete.

        Raises:
            ProviderError: On a timeout, connection failure, error status, malformed data or
                a stream that ends early.
        """
        payload = self.build_payload(request, model, stream=True)
        url = f"{self._base_url}/chat/completions"
        client_wants_usage = bool((request.get("stream_options") or {}).get("include_usage"))

        # Single absolute first-token deadline: comments, blanks, and empty chunks never reset it.
        now = time.monotonic()
        first_token_deadline = now + self._first_token_timeout_s
        total_deadline = now + TOTAL_TIMEOUT_S

        try:
            async with asyncio.timeout(max(0.001, first_token_deadline - time.monotonic())):
                stream_ctx = self._client.stream(
                    "POST", url, headers=self._headers(), json=payload
                )
                resp = await stream_ctx.__aenter__()
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ProviderError(
                "timeout",
                provider=self.provider_name,
                message=f"{self.provider_name} timed out before first token",
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                "connection",
                provider=self.provider_name,
                message=f"{self.provider_name} connection error: {type(exc).__name__}",
            ) from exc

        try:
            if resp.status_code != 200:
                await resp.aread()
                raise ProviderError(
                    classify_http_status(resp.status_code),
                    provider=self.provider_name,
                    status=resp.status_code,
                    retry_after=parse_retry_after(resp.headers),
                    message=safe_error_snippet(resp, self._api_key),
                )

            got_first_content = False
            saw_finish_reason = False
            saw_done = False
            lines = resp.aiter_lines()

            while True:
                now = time.monotonic()
                remaining_total = total_deadline - now
                if remaining_total <= 0:
                    raise ProviderError(
                        "timeout",
                        provider=self.provider_name,
                        message=f"{self.provider_name} exceeded total stream timeout",
                    )
                if not got_first_content:
                    remaining_first = first_token_deadline - now
                    if remaining_first <= 0:
                        raise ProviderError(
                            "timeout",
                            provider=self.provider_name,
                            message=f"{self.provider_name} timed out before first token",
                        )
                    step_timeout = min(remaining_total, remaining_first)
                else:
                    step_timeout = min(remaining_total, BETWEEN_CHUNKS_TIMEOUT_S)

                try:
                    async with asyncio.timeout(step_timeout):
                        line = await anext(lines)
                except StopAsyncIteration:
                    break
                except (TimeoutError, httpx.TimeoutException) as exc:
                    raise ProviderError(
                        "timeout",
                        provider=self.provider_name,
                        message=f"{self.provider_name} stream timed out",
                    ) from exc
                except httpx.HTTPError as exc:
                    raise ProviderError(
                        "connection",
                        provider=self.provider_name,
                        message=f"{self.provider_name} stream connection error: {type(exc).__name__}",
                    ) from exc

                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue

                raw_data = line[5:].strip()
                if not raw_data:
                    continue
                if raw_data == "[DONE]":
                    saw_done = True
                    break

                try:
                    chunk_data = json.loads(raw_data)
                except ValueError as exc:
                    raise ProviderError(
                        "stream_error",
                        provider=self.provider_name,
                        message=f"{self.provider_name} sent malformed SSE JSON",
                    ) from exc

                if not isinstance(chunk_data, dict):
                    raise ProviderError(
                        "stream_error",
                        provider=self.provider_name,
                        message=f"{self.provider_name} sent non-object SSE event",
                    )

                if "error" in chunk_data:
                    err_obj = chunk_data["error"]
                    err_msg = (
                        err_obj.get("message", "Mid-stream provider error")
                        if isinstance(err_obj, dict)
                        else str(err_obj)
                    )
                    raise ProviderError(
                        "stream_error",
                        provider=self.provider_name,
                        message=err_msg[:200],
                    )

                raw_choices = chunk_data.get("choices")
                if raw_choices is not None:
                    if not isinstance(raw_choices, list) or any(
                        not isinstance(c, dict) for c in raw_choices
                    ):
                        raise ProviderError(
                            "stream_error",
                            provider=self.provider_name,
                            message=f"{self.provider_name} sent malformed choices in stream chunk",
                        )
                    for c in raw_choices:
                        if c.get("finish_reason") is not None:
                            saw_finish_reason = True

                usage: Usage | None = None
                raw_usage = chunk_data.get("usage")
                if isinstance(raw_usage, dict):
                    usage = Usage(
                        prompt_tokens=int(raw_usage.get("prompt_tokens") or 0),
                        completion_tokens=int(raw_usage.get("completion_tokens") or 0),
                        total_tokens=int(raw_usage.get("total_tokens") or 0),
                    )

                choices = raw_choices or []
                is_usage_only = bool(usage is not None and len(choices) == 0)

                if not client_wants_usage and not is_usage_only and "usage" in chunk_data:
                    chunk_data = {k: v for k, v in chunk_data.items() if k != "usage"}

                chunk = StreamChunk(
                    data=chunk_data,
                    is_usage_only=is_usage_only,
                    usage=usage,
                )
                if chunk_has_content(chunk):
                    got_first_content = True
                yield chunk

            # A finish_reason without [DONE] is a complete stream; [DONE] without
            # finish_reason (or EOF without finish_reason) is still an error.
            if not saw_finish_reason:
                raise ProviderError(
                    "stream_error",
                    provider=self.provider_name,
                    message=f"{self.provider_name} stream ended without finish_reason",
                )
        finally:
            # Always close the upstream HTTP stream, including on client disconnect.
            await stream_ctx.__aexit__(None, None, None)
