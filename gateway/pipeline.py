"""Handles one chat completion from model selection to the final response byte.

Steps: resolve the team route and candidate order, apply chaos and circuit-breaker
checks, retry and fall back across providers within one 90-second shared deadline,
then return JSON or a stream of server-sent events (SSE).

Not built yet: rate limits, budgets, guardrails, semantic cache and tracing. See
CHECKLIST.md for progress.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from typing import Any

import httpx
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.auth import AuthContext
from gateway.breaker import BreakerDecision, CircuitBreaker, should_count_error
from gateway.providers.anthropic import AnthropicAdapter
from gateway.providers.base import (
    TOTAL_TIMEOUT_S,
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    chunk_has_content,
)
from gateway.providers.openai_compat import OpenAICompatAdapter
from gateway.router import (
    DEFAULT_ROUTE,
    build_candidate_order,
    fetch_ttft_map,
    parse_chaos_header,
    record_ttft,
    resolve_route,
)
from shared.config import Settings
from shared.models import ModelConfig, ModelRegistry
from shared.schemas import APIError, ChatCompletionRequest, error_payload

MAX_ATTEMPTS_PER_MODEL = 2
PLAIN_ATTEMPT_CAP_S = 45.0
# Timeout and provider-side 4xx (401/402/403/404) move straight to the next candidate.
RETRYABLE_ERROR_KINDS: frozenset[str] = frozenset(
    {"rate_limit", "server_error", "connection"}
)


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
                first_token_timeout_s=prov_cfg.first_token_timeout_s,
            )
        elif prov_cfg.protocol == "anthropic_messages":
            adapters[name] = AnthropicAdapter(
                api_key=api_key,
                http_client=http_client,
                base_url=prov_cfg.base_url,
                api_version=prov_cfg.api_version or "2026-10-21",
                first_token_timeout_s=prov_cfg.first_token_timeout_s,
            )
    return adapters


def select_model_and_adapter(
    requested_model: str,
    registry: ModelRegistry,
    adapters: dict[str, ProviderAdapter],
) -> tuple[ModelConfig, ProviderAdapter]:
    """Choose the first configured model and adapter using the default cheapest route.

    - A known model ID tries that model first, then falls back if its provider has no key.
    - Any other name, including ``auto``, uses the cheapest configured model.

    Raises:
        APIError: 503 ``all_providers_failed`` if no suitable provider has a key.
    """
    known = registry.get_model(requested_model)
    for candidate in build_candidate_order(DEFAULT_ROUTE, known, registry):
        adapter = adapters.get(candidate.provider)
        if adapter is not None:
            return candidate, adapter
    raise APIError(503, "all_providers_failed", "No LLM providers are configured.")


def provider_error_to_api_error(exc: ProviderError) -> APIError:
    """Convert a provider failure into the error our client sees.

    A request the provider rejected as invalid (400/422) becomes 400, because the caller
    must fix it. Every other failure becomes 503, because the caller did nothing wrong.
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
    fallback: bool,
    overhead_ms: int,
) -> dict[str, str]:
    """Build the X-Tomato-* headers that show how a request was handled."""
    return {
        "X-Tomato-Trace-Id": trace_id,
        "X-Tomato-Provider": provider,
        "X-Tomato-Model": model_id,
        "X-Tomato-Cache": cache_status,
        "X-Tomato-Fallback": "true" if fallback else "false",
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


def _should_retry_error(exc: ProviderError, attempt: int, decision: BreakerDecision) -> bool:
    """Return True if this candidate should be retried once more."""
    if attempt + 1 >= MAX_ATTEMPTS_PER_MODEL or decision.is_probe:
        return False
    if exc.kind not in RETRYABLE_ERROR_KINDS:
        return False
    if exc.kind == "rate_limit":
        # Section 8: on 429, move on immediately unless Retry-After is 1 s or less.
        return exc.retry_after is not None and exc.retry_after <= 1.0
    return True


def _backoff_seconds(
    exc: ProviderError,
    attempt: int,
    rng_fn: Callable[[], float],
) -> float:
    if exc.kind == "rate_limit" and exc.retry_after is not None and exc.retry_after <= 1.0:
        return max(0.0, exc.retry_after)
    return max(0.0, rng_fn() * (0.2 * (2**attempt)))


async def handle_chat_completions(
    *,
    raw_request: Request,
    body: ChatCompletionRequest,
    auth_ctx: AuthContext,
    registry: ModelRegistry,
    adapters: dict[str, ProviderAdapter],
    redis_client: Any = None,
    breaker: CircuitBreaker | None = None,
    request_start: float | None = None,
    redis_state: dict[str, bool] | None = None,
    background_tasks: set[asyncio.Task[Any]] | None = None,
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    rng_fn: Callable[[], float] = random.random,
) -> Response:
    """Run one chat completion with routing, retries, circuit breaker, chaos, and fallback.

    Streaming waits for the first real content before sending HTTP 200. Until then a
    provider failure closes that stream and falls back to the next candidate. Once HTTP
    200 is sent the status cannot change, so later failures are sent as an SSE error
    event and the stream ends without ``[DONE]``.

    ``X-Tomato-Overhead-Ms`` is the gateway's own time: total elapsed time minus
    provider waits and retry backoff sleeps. Recording outcomes (breaker success/TTFT)
    runs in tracked background tasks so it never delays the response or ``[DONE]``.
    """
    req_start = request_start if request_start is not None else time.perf_counter()
    deadline = time.monotonic() + TOTAL_TIMEOUT_S
    trace_id = f"tr_{uuid.uuid4().hex[:16]}"
    cache_header = raw_request.headers.get("x-tomato-cache", "").strip().lower()
    cache_status = "BYPASS" if cache_header == "bypass" else "MISS"
    chaos_provider = parse_chaos_header(
        raw_request.headers.get("x-tomato-chaos"),
        set(registry.providers.keys()),
    )

    active_breaker = breaker if breaker is not None else CircuitBreaker(redis_client)
    redis_healthy = redis_state.get("ok", True) if redis_state is not None else True
    route, requested_model = resolve_route(body.model, auth_ctx, registry)
    ttft_map: dict[tuple[str, str], float] = {}
    if route.policy == "fastest" and redis_healthy:
        ttft_map, redis_healthy = await fetch_ttft_map(redis_client, registry)
    candidates = build_candidate_order(route, requested_model, registry, ttft_map)

    if not candidates:
        raise APIError(
            503,
            "all_providers_failed",
            "All providers failed: no eligible models in route.",
        )

    # When a policy chooses the model, exclude unconfigured providers before picking
    # first_choice_id. When a model is requested by name, keep it as first_choice_id
    # so falling back from an unconfigured named model reports X-Tomato-Fallback: true.
    if requested_model is not None:
        first_choice_id = requested_model.id
    else:
        configured = [c for c in candidates if c.provider in adapters]
        first_choice_id = configured[0].id if configured else candidates[0].id

    req_dict: dict[str, Any] = body.model_dump(exclude_none=True)
    include_usage = bool(body.stream_options and body.stream_options.include_usage)

    excluded_wait_s = 0.0
    failure_reasons: list[str] = []
    open_breaker_candidates: list[tuple[int, ModelConfig]] = []

    def spawn_bg(coro: Coroutine[Any, Any, Any]) -> None:
        """Run non-blocking outcome writes in a tracked task drained on shutdown."""
        task = asyncio.create_task(coro)
        if background_tasks is not None:
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)

    async def safe_record_success(cand: ModelConfig, dec: BreakerDecision) -> None:
        nonlocal redis_healthy
        if not redis_healthy:
            return
        state, _ = await active_breaker.record_success(cand.provider, cand.id, decision=dec)
        if state == "bypassed" and redis_client is not None and hasattr(redis_client, "register_script"):
            redis_healthy = False

    async def safe_record_failure(
        cand: ModelConfig,
        dec: BreakerDecision | None = None,
        *,
        retry_after_s: float | None = None,
        team_id: int | None = None,
        is_chaos: bool = False,
    ) -> None:
        nonlocal redis_healthy
        if not redis_healthy:
            return
        state, _ = await active_breaker.record_failure(
            cand.provider,
            cand.id,
            decision=dec,
            retry_after_s=retry_after_s,
            team_id=team_id,
            is_chaos=is_chaos,
        )
        if state == "bypassed" and redis_client is not None and hasattr(redis_client, "register_script"):
            redis_healthy = False

    async def safe_record_ttft(cand: ModelConfig, ttft_ms: float) -> None:
        nonlocal redis_healthy
        if not redis_healthy:
            return
        ok = await record_ttft(redis_client, cand.provider, cand.id, ttft_ms)
        if not ok:
            redis_healthy = False

    async def try_candidate(
        candidate: ModelConfig,
        decision: BreakerDecision,
        *,
        allow_retry: bool = True,
        has_more_candidates: bool = False,
    ) -> Response | None:
        nonlocal excluded_wait_s
        adapter = adapters[candidate.provider]
        max_attempts = MAX_ATTEMPTS_PER_MODEL if allow_retry else 1

        for attempt in range(max_attempts):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                await active_breaker.release_probe(
                    candidate.provider, candidate.id, decision=decision
                )
                failure_reasons.append(
                    f"{candidate.provider}/{candidate.id}: request deadline exceeded"
                )
                return None

            if not body.stream:
                # Cap each plain attempt at 45 s while another usable candidate remains;
                # the last candidate gets all remaining time.
                attempt_timeout = (
                    min(remaining, PLAIN_ATTEMPT_CAP_S) if has_more_candidates else remaining
                )
                wait_start = time.perf_counter()
                try:
                    async with asyncio.timeout(attempt_timeout):
                        result = await adapter.complete(req_dict, candidate)
                except asyncio.CancelledError:
                    await active_breaker.release_probe(
                        candidate.provider, candidate.id, decision=decision
                    )
                    raise
                except TimeoutError:
                    excluded_wait_s += time.perf_counter() - wait_start
                    exc = ProviderError(
                        "timeout",
                        provider=candidate.provider,
                        message="plain attempt timed out",
                    )
                except ProviderError as err:
                    excluded_wait_s += time.perf_counter() - wait_start
                    exc = err
                else:
                    excluded_wait_s += time.perf_counter() - wait_start
                    # Do not delay the response while recording breaker success.
                    # TTFT is recorded only for streaming calls, not plain calls.
                    if redis_healthy:
                        spawn_bg(safe_record_success(candidate, decision))
                    overhead_ms = max(
                        0, int(((time.perf_counter() - req_start) - excluded_wait_s) * 1000)
                    )
                    headers = _tomato_headers(
                        trace_id=trace_id,
                        provider=result.provider,
                        model_id=result.model,
                        cache_status=cache_status,
                        fallback=(candidate.id != first_choice_id),
                        overhead_ms=overhead_ms,
                    )
                    return JSONResponse(status_code=200, content=result.payload, headers=headers)
            else:
                upstream = adapter.stream(req_dict, candidate)
                buffered: list[StreamChunk] = []
                ttft_start = time.perf_counter()
                exc: ProviderError | None = None

                try:
                    while True:
                        step_remaining = deadline - time.monotonic()
                        if step_remaining <= 0:
                            raise TimeoutError
                        wait_start = time.perf_counter()
                        try:
                            async with asyncio.timeout(step_remaining):
                                chunk = await anext(upstream)
                        finally:
                            excluded_wait_s += time.perf_counter() - wait_start
                        buffered.append(chunk)
                        if chunk_has_content(chunk):
                            break
                except asyncio.CancelledError:
                    await upstream.aclose()
                    await active_breaker.release_probe(
                        candidate.provider, candidate.id, decision=decision
                    )
                    raise
                except StopAsyncIteration:
                    await upstream.aclose()
                    exc = ProviderError(
                        "stream_error",
                        provider=candidate.provider,
                        message="stream closed before emitting content",
                    )
                except TimeoutError:
                    await upstream.aclose()
                    exc = ProviderError(
                        "timeout",
                        provider=candidate.provider,
                        message="request deadline exceeded",
                    )
                except ProviderError as err:
                    await upstream.aclose()
                    exc = err
                except Exception:
                    await upstream.aclose()
                    await active_breaker.release_probe(
                        candidate.provider, candidate.id, decision=decision
                    )
                    raise
                else:
                    ttft_ms = (time.perf_counter() - ttft_start) * 1000.0
                    if redis_healthy:
                        spawn_bg(safe_record_ttft(candidate, ttft_ms))
                    overhead_ms = max(
                        0, int(((time.perf_counter() - req_start) - excluded_wait_s) * 1000)
                    )
                    headers = _tomato_headers(
                        trace_id=trace_id,
                        provider=candidate.provider,
                        model_id=candidate.id,
                        cache_status=cache_status,
                        fallback=(candidate.id != first_choice_id),
                        overhead_ms=overhead_ms,
                    )

                    async def event_stream(
                        _upstream: AsyncIterator[StreamChunk] = upstream,
                        _buffered: list[StreamChunk] = buffered,
                        _candidate: ModelConfig = candidate,
                        _decision: BreakerDecision = decision,
                    ) -> AsyncIterator[str]:
                        """Send the held-back chunks, then relay the rest as they arrive.

                        Closes the provider connection however the stream ends, including
                        when the client disconnects, so we do not keep paying for unread
                        tokens. Outcome writes run in background tasks so [DONE] is never
                        delayed by Redis.
                        """
                        outcome_recorded = False
                        try:
                            for buffered_chunk in _buffered:
                                if _should_forward_chunk(buffered_chunk, include_usage):
                                    yield f"data: {json.dumps(buffered_chunk.data)}\n\n"

                            while True:
                                if await raw_request.is_disconnected():
                                    break
                                rem = deadline - time.monotonic()
                                if rem <= 0:
                                    if redis_healthy:
                                        spawn_bg(safe_record_failure(_candidate, _decision))
                                    outcome_recorded = True
                                    err = error_payload(
                                        message=f"Provider {_candidate.provider} timed out mid-stream.",
                                        code="all_providers_failed",
                                        error_type="server_error",
                                    )
                                    yield f"data: {json.dumps(err)}\n\n"
                                    break
                                try:
                                    async with asyncio.timeout(rem):
                                        chunk = await anext(_upstream)
                                except StopAsyncIteration:
                                    if redis_healthy:
                                        spawn_bg(safe_record_success(_candidate, _decision))
                                    outcome_recorded = True
                                    yield "data: [DONE]\n\n"
                                    break
                                except TimeoutError:
                                    if redis_healthy:
                                        spawn_bg(safe_record_failure(_candidate, _decision))
                                    outcome_recorded = True
                                    err = error_payload(
                                        message=f"Provider {_candidate.provider} timed out mid-stream.",
                                        code="all_providers_failed",
                                        error_type="server_error",
                                    )
                                    yield f"data: {json.dumps(err)}\n\n"
                                    break
                                except ProviderError as stream_err:
                                    if should_count_error(stream_err):
                                        if redis_healthy:
                                            spawn_bg(
                                                safe_record_failure(
                                                    _candidate,
                                                    _decision,
                                                    retry_after_s=stream_err.retry_after,
                                                )
                                            )
                                        outcome_recorded = True
                                    err = error_payload(
                                        message=(
                                            f"Provider {stream_err.provider} failed mid-stream: "
                                            f"{stream_err.message}"
                                        ),
                                        code="all_providers_failed",
                                        error_type="server_error",
                                    )
                                    yield f"data: {json.dumps(err)}\n\n"
                                    break

                                if _should_forward_chunk(chunk, include_usage):
                                    yield f"data: {json.dumps(chunk.data)}\n\n"
                        except asyncio.CancelledError:
                            raise
                        finally:
                            await _upstream.aclose()
                            if not outcome_recorded and redis_healthy:
                                # Client disconnected mid-probe: release lock without counting failure.
                                spawn_bg(
                                    active_breaker.release_probe(
                                        _candidate.provider,
                                        _candidate.id,
                                        decision=_decision,
                                    )
                                )

                    return StreamingResponse(
                        event_stream(),
                        status_code=200,
                        media_type="text/event-stream",
                        headers=headers,
                    )

            # Handle ProviderError raised during plain call or before first stream content.
            assert exc is not None
            if exc.kind == "bad_request":
                # 400/422 request error: never retry, never fall back, never count in breaker.
                if redis_healthy:
                    spawn_bg(
                        active_breaker.release_probe(
                            candidate.provider, candidate.id, decision=decision
                        )
                    )
                raise provider_error_to_api_error(exc)

            if should_count_error(exc):
                await safe_record_failure(
                    candidate,
                    decision,
                    retry_after_s=exc.retry_after,
                )

            if _should_retry_error(exc, attempt, decision):
                delay = _backoff_seconds(exc, attempt, rng_fn)
                rem_after = deadline - time.monotonic()
                if rem_after > 0:
                    sleep_time = min(delay, rem_after)
                    if sleep_time > 0:
                        t_sleep = time.perf_counter()
                        await sleep_fn(sleep_time)
                        excluded_wait_s += time.perf_counter() - t_sleep
                    continue

            failure_reasons.append(f"{candidate.provider}/{candidate.id}: {exc.kind} ({exc.message})")
            return None

        return None

    for idx, candidate in enumerate(candidates):
        if deadline - time.monotonic() <= 0:
            failure_reasons.append(f"{candidate.provider}/{candidate.id}: request deadline exceeded")
            break

        if chaos_provider is not None and candidate.provider == chaos_provider:
            if redis_healthy:
                spawn_bg(
                    safe_record_failure(
                        candidate,
                        team_id=auth_ctx.team_id,
                        is_chaos=True,
                    )
                )
            failure_reasons.append(f"{candidate.provider}/{candidate.id}: chaos fail-provider")
            continue

        if candidate.provider not in adapters:
            failure_reasons.append(f"{candidate.provider}/{candidate.id}: provider not configured")
            continue

        if redis_healthy:
            decision = await active_breaker.check(candidate.provider, candidate.id, is_chaos=False)
            if decision.redis_failed:
                redis_healthy = False
        else:
            decision = BreakerDecision(allowed=True, state="bypassed")

        if not decision.allowed:
            open_breaker_candidates.append((decision.open_until_ms, candidate))
            failure_reasons.append(
                f"{candidate.provider}/{candidate.id}: circuit breaker {decision.state}"
            )
            continue

        has_more = any(
            c.provider in adapters and c.provider != chaos_provider
            for c in candidates[idx + 1 :]
        ) or bool(open_breaker_candidates)

        resp = await try_candidate(
            candidate,
            decision,
            allow_retry=True,
            has_more_candidates=has_more,
        )
        if resp is not None:
            return resp

    # Section 8: if all breakers are open, try the single one closest to recovery.
    if open_breaker_candidates and deadline - time.monotonic() > 0:
        open_breaker_candidates.sort(key=lambda item: item[0])
        _until, recovery_candidate = open_breaker_candidates[0]
        resp = await try_candidate(
            recovery_candidate,
            BreakerDecision(allowed=True, state="forced_probe"),
            allow_retry=False,
            has_more_candidates=False,
        )
        if resp is not None:
            return resp

    summary = "; ".join(failure_reasons) if failure_reasons else "no providers available"
    raise APIError(
        503,
        "all_providers_failed",
        f"All providers failed: {summary}",
    )
