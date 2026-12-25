"""Handles one chat completion from model selection to the final response byte.

Steps: choose a model, call its provider, then return JSON or a stream of
server-sent events (SSE).

Not built yet: fallback, rate limits, budgets, guardrails and caching. See
CHECKLIST.md for progress.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.providers.anthropic import AnthropicAdapter
from gateway.providers.base import ProviderAdapter, ProviderError, StreamChunk, chunk_has_content
from gateway.providers.openai_compat import OpenAICompatAdapter
from shared.config import Settings
from shared.models import ModelConfig, ModelRegistry
from shared.schemas import APIError, ChatCompletionRequest, error_payload


def build_provider_adapters(
    settings: Settings,
    registry: ModelRegistry,
    http_client: httpx.AsyncClient,
) -> dict[str, ProviderAdapter]:
    """Create one adapter for each provider that has an API key.

    Providers without a key are skipped, so the platform runs with any subset of them.

    Returns:
        Provider name mapped to its adapter, for example ``{"groq": <adapter>}``.
    """
    adapters: dict[str, ProviderAdapter] = {}
    for name, prov_cfg in registry.providers.items():
        api_key = settings.provider_api_key(name)
        if not api_key:
            continue
        if prov_cfg.protocol == "openai_compat":
            adapters[name] = OpenAICompatAdapter(
                provider_name=name,
                base_url=prov_cfg.base_url,
                api_key=api_key,
                http_client=http_client,
            )
        elif prov_cfg.protocol == "anthropic_messages":
            adapters[name] = AnthropicAdapter(
                api_key=api_key,
                http_client=http_client,
                base_url=prov_cfg.base_url,
                api_version=prov_cfg.api_version or "2026-10-21",
            )
    return adapters


def select_model_and_adapter(
    requested_model: str,
    registry: ModelRegistry,
    adapters: dict[str, ProviderAdapter],
) -> tuple[ModelConfig, ProviderAdapter]:
    """Choose the model for a request and the adapter that can call it.

    - A known model ID uses exactly that model.
    - Any other name, including ``auto``, uses the cheapest configured model. Unknown
      names are never a 404, because the public contract requires them to work.

    This is temporary: per-team routing policies will replace the "cheapest" rule.

    Raises:
        APIError: 503 ``all_providers_failed`` if no suitable provider has a key.
    """
    known = registry.get_model(requested_model)
    if known is not None:
        adapter = adapters.get(known.provider)
        if adapter is None:
            raise APIError(
                503,
                "all_providers_failed",
                f"Provider '{known.provider}' for model '{known.id}' is not configured.",
            )
        return known, adapter

    cheapest = registry.cheapest_for_providers(set(adapters.keys()))
    if cheapest is None:
        raise APIError(
            503,
            "all_providers_failed",
            "No LLM providers are configured.",
        )
    return cheapest, adapters[cheapest.provider]


def provider_error_to_api_error(exc: ProviderError) -> APIError:
    """Convert a provider failure into the error our client sees.

    A request the provider rejected as invalid becomes 400, because the caller must
    fix it. Every other failure becomes 503, because the caller did nothing wrong.
    """
    if exc.kind == "bad_request":
        return APIError(
            400,
            "invalid_request",
            f"{exc.provider}: {exc.message}",
        )
    return APIError(
        503,
        "all_providers_failed",
        f"Provider {exc.provider} failed ({exc.kind}): {exc.message}",
    )


def _tomato_headers(
    *,
    trace_id: str,
    provider: str,
    model_id: str,
    cache_status: str,
    overhead_ms: int,
) -> dict[str, str]:
    """Build the X-Tomato-* headers that show how a request was handled.

    ``X-Tomato-Fallback`` is always "false" until fallback is built.
    """
    return {
        "X-Tomato-Trace-Id": trace_id,
        "X-Tomato-Provider": provider,
        "X-Tomato-Model": model_id,
        "X-Tomato-Cache": cache_status,
        "X-Tomato-Fallback": "false",
        "X-Tomato-Overhead-Ms": str(overhead_ms),
    }


def _should_forward_chunk(chunk: StreamChunk, include_usage: bool) -> bool:
    """Decide whether the client should receive this chunk.

    We always ask providers for token usage, but the OpenAI format sends the usage
    chunk only to clients that set ``stream_options.include_usage``.
    """
    if chunk.is_usage_only and not include_usage:
        return False
    return True


async def handle_chat_completions(
    *,
    raw_request: Request,
    body: ChatCompletionRequest,
    registry: ModelRegistry,
    adapters: dict[str, ProviderAdapter],
    request_start: float | None = None,
) -> Response:
    """Run one chat completion and return a JSON or streaming response.

    Streaming waits for the first real content before sending HTTP 200. Until then a
    provider failure can still be returned as a normal error status. Once the 200 is
    sent the status cannot change, so later failures are sent as an SSE error event
    and the stream ends without ``[DONE]``.

    ``X-Tomato-Overhead-Ms`` is the gateway's own time: total elapsed time minus the
    time spent waiting for the provider. For streams it stops at the first content.

    Args:
        raw_request: Used to read headers and notice when the client disconnects.
        body: The validated request body.
        registry: All known providers and models.
        adapters: Configured providers, by name.
        request_start: ``time.perf_counter()`` taken before authentication, so that
            authentication counts as overhead. Defaults to now.

    Raises:
        APIError: 400 or 503 if the provider fails before any content arrives.
    """
    req_start = request_start if request_start is not None else time.perf_counter()
    trace_id = f"tr_{uuid.uuid4().hex[:16]}"
    cache_header = raw_request.headers.get("x-tomato-cache", "").strip().lower()
    cache_status = "BYPASS" if cache_header == "bypass" else "MISS"

    model_cfg, adapter = select_model_and_adapter(body.model, registry, adapters)
    req_dict: dict[str, Any] = body.model_dump(exclude_none=True)

    if not body.stream:
        provider_start = time.perf_counter()
        try:
            result = await adapter.complete(req_dict, model_cfg)
        except ProviderError as exc:
            raise provider_error_to_api_error(exc) from exc
        provider_wait_s = time.perf_counter() - provider_start
        overhead_ms = max(0, int(((time.perf_counter() - req_start) - provider_wait_s) * 1000))

        headers = _tomato_headers(
            trace_id=trace_id,
            provider=result.provider,
            model_id=result.model,
            cache_status=cache_status,
            overhead_ms=overhead_ms,
        )
        return JSONResponse(status_code=200, content=result.payload, headers=headers)

    # Streaming path: buffer role-only/empty chunks until the FIRST real content chunk
    # (non-empty text, tool call, or finish_reason) arrives before sending HTTP 200 headers.
    include_usage = bool(body.stream_options and body.stream_options.include_usage)
    upstream = adapter.stream(req_dict, model_cfg)
    buffered: list[StreamChunk] = []
    provider_wait_s = 0.0

    try:
        while True:
            wait_start = time.perf_counter()
            try:
                chunk = await anext(upstream)
            finally:
                provider_wait_s += time.perf_counter() - wait_start
            buffered.append(chunk)
            if chunk_has_content(chunk):
                break
    except StopAsyncIteration as exc:
        await upstream.aclose()
        raise APIError(
            503,
            "all_providers_failed",
            f"Provider {model_cfg.provider} closed stream before emitting any content.",
        ) from exc
    except ProviderError as exc:
        await upstream.aclose()
        raise provider_error_to_api_error(exc) from exc
    except Exception:
        await upstream.aclose()
        raise

    # Overhead = gateway time only (excluding time waiting on the provider).
    overhead_ms = max(0, int(((time.perf_counter() - req_start) - provider_wait_s) * 1000))
    headers = _tomato_headers(
        trace_id=trace_id,
        provider=model_cfg.provider,
        model_id=model_cfg.id,
        cache_status=cache_status,
        overhead_ms=overhead_ms,
    )

    async def event_stream() -> AsyncIterator[str]:
        """Send the held-back chunks, then relay the rest as they arrive.

        Closes the provider connection however the stream ends, including when the
        client disconnects, so we do not keep paying for unread tokens.
        """
        try:
            for buffered_chunk in buffered:
                if _should_forward_chunk(buffered_chunk, include_usage):
                    yield f"data: {json.dumps(buffered_chunk.data)}\n\n"

            while True:
                if await raw_request.is_disconnected():
                    break
                try:
                    chunk = await anext(upstream)
                except StopAsyncIteration:
                    yield "data: [DONE]\n\n"
                    break
                except ProviderError as exc:
                    err = error_payload(
                        message=f"Provider {exc.provider} failed mid-stream: {exc.message}",
                        code="all_providers_failed",
                        error_type="server_error",
                    )
                    yield f"data: {json.dumps(err)}\n\n"
                    break

                if _should_forward_chunk(chunk, include_usage):
                    yield f"data: {json.dumps(chunk.data)}\n\n"
        except asyncio.CancelledError:
            # Client disconnected; close upstream in finally and propagate cancellation.
            raise
        finally:
            await upstream.aclose()

    return StreamingResponse(
        event_stream(),
        status_code=200,
        media_type="text/event-stream",
        headers=headers,
    )
