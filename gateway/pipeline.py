"""Handles one chat completion from rate limits and guardrails to the final response byte.

Called by ``gateway/app.py`` right after API-key authentication. Runs in fixed order:
rate limit -> client JSON schema check -> PII redaction -> blocked topics -> budget
reservation -> routed provider call (with retries, circuit breaker, chaos, and fallback
within one 90-second shared deadline) -> optional JSON schema validation and single
repair -> budget settlement in ``finally``.

Everything after PII redaction (including token estimates and topic classification) uses
only the redacted request. Outcome writes (breaker, TTFT, budget settlement) run in
tracked background tasks so they never delay the final byte or ``[DONE]``.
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
from gateway.budget import BudgetManager, Reservation
from gateway.guardrails.pii import redact_request
from gateway.guardrails.schema import (
    SchemaExecutionContext,
    execute_schema_call,
    run_schema_completion,
    validate_client_response_format,
)
from gateway.guardrails.topics import check_blocked_topics
from gateway.limits import RateLimiter
from gateway.providers.anthropic import AnthropicAdapter
from gateway.providers.base import (
    TOTAL_TIMEOUT_S,
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    Usage,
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
from gateway.usage import (
    calculate_cost_micro_inr,
    extract_plain_output,
    reserve_input_tokens_upper_bound,
    resolve_output_cap,
    resolve_usage,
)
from shared.config import PAID_PROVIDERS, Settings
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
    if exc.kind == "invalid_json_output":
        return APIError(
            422,
            "schema_validation_failed",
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
        # On HTTP 429, move on immediately unless Retry-After is 1 s or less.
        return exc.retry_after is not None and exc.retry_after <= 1.0
    return True


def _backoff_seconds(
    exc: ProviderError,
    attempt: int,
    rng_fn: Callable[[], float],
) -> float:
    """Return jittered retry delay in seconds (or Retry-After when 429 is <= 1 s)."""
    if exc.kind == "rate_limit" and exc.retry_after is not None and exc.retry_after <= 1.0:
        return max(0.0, exc.retry_after)
    return max(0.0, rng_fn() * (0.2 * (2**attempt)))


def _accumulate_stream_chunk(
    chunk: StreamChunk,
    text_parts: list[str],
    tool_calls_by_idx: dict[int, dict[str, str]],
) -> Usage | None:
    """Extract text, tool-call fragments, and latest reported usage from one stream chunk."""
    choices = chunk.data.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            # Providers bill hidden reasoning as output, so count it as well as the answer.
            for field in ("content", "reasoning", "reasoning_content"):
                text = delta.get(field)
                if isinstance(text, str) and text:
                    text_parts.append(text)
            tcs = delta.get("tool_calls")
            if isinstance(tcs, list):
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_by_idx.setdefault(idx, {"name": "", "arguments": ""})
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            entry["name"] = str(fn["name"])
                        if fn.get("arguments"):
                            entry["arguments"] += str(fn["arguments"])
    return chunk.usage


async def handle_chat_completions(
    *,
    raw_request: Request,
    body: ChatCompletionRequest,
    auth_ctx: AuthContext,
    registry: ModelRegistry,
    adapters: dict[str, ProviderAdapter],
    redis_client: Any = None,
    breaker: CircuitBreaker | None = None,
    rate_limiter: RateLimiter | None = None,
    budget_manager: BudgetManager | None = None,
    usd_inr: int = 90,
    request_start: float | None = None,
    redis_state: dict[str, bool] | None = None,
    background_tasks: set[asyncio.Task[Any]] | None = None,
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    rng_fn: Callable[[], float] = random.random,
) -> Response:
    """Run one chat completion with rate limits, budget reserve/settle, routing, and fallback.

    Streaming waits for the first real content before sending HTTP 200. Until then a
    provider failure closes that stream and falls back to the next candidate. Once HTTP
    200 is sent the status cannot change, so later failures are sent as an SSE error
    event and the stream ends without ``[DONE]``.

    ``X-Tomato-Overhead-Ms`` is the gateway's own time: total elapsed time minus
    provider waits and retry backoff sleeps. Outcome writes (breaker, TTFT, budget
    settlement) run in tracked background tasks so they never delay the response or
    ``[DONE]`` and cannot be aborted by client cancellation.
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

    active_redis_state = redis_state if redis_state is not None else {"ok": True}
    active_breaker = breaker if breaker is not None else CircuitBreaker(redis_client)
    active_limiter = rate_limiter if rate_limiter is not None else RateLimiter(redis_client)
    active_budget = budget_manager if budget_manager is not None else BudgetManager(redis_client)

    # 1. Per-key RPM rate limit (runs right after auth, before guardrails/budget/providers).
    await active_limiter.check(
        auth_ctx.key_id,
        auth_ctx.rpm,
        redis_state=active_redis_state,
    )

    # 2. Validate client JSON schema upfront (400 before PII/topics/budget/provider).
    schema_spec = validate_client_response_format(body.response_format)

    # 3. Redact PII before anything else touches the request (including token estimates).
    raw_req_dict: dict[str, Any] = body.model_dump(exclude_none=True)
    req_dict, _pii_redacted = redact_request(raw_req_dict)
    include_usage = bool(body.stream_options and body.stream_options.include_usage)

    # 4. Blocked topics (keyword match, then free-tier classifier on redacted user text).
    topic_result = await check_blocked_topics(
        redacted_request=req_dict,
        blocked_topics=auth_ctx.blocked_topics,
        team_id=auth_ctx.team_id,
        registry=registry,
        adapters=adapters,
        breaker=active_breaker,
        redis_client=redis_client,
        redis_state=active_redis_state,
        chaos_provider=chaos_provider,
        request_deadline=deadline,
    )
    excluded_wait_s = topic_result.classifier_wait_s

    route, requested_model = resolve_route(body.model, auth_ctx, registry)
    ttft_map: dict[tuple[str, str], float] = {}
    if route.policy == "fastest" and active_redis_state.get("ok", True):
        ttft_map, ttft_ok = await fetch_ttft_map(redis_client, registry)
        if not ttft_ok:
            active_redis_state["ok"] = False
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

    # 5. Output cap & reservation upper bounds (computed on the redacted request).
    output_cap, apply_default_cap = resolve_output_cap(req_dict)
    if apply_default_cap:
        req_dict["max_tokens"] = output_cap

    usable_candidates = [
        c for c in candidates if c.provider in adapters and c.provider != chaos_provider
    ]

    async def reserve_team_for_request(target_req: dict[str, Any]) -> tuple[Reservation, int, int]:
        """Compute upper-bound token/rupee reservation for ``target_req`` and reserve team budget."""
        call_output_cap, _ = resolve_output_cap(target_req)
        try:
            call_in_tokens = reserve_input_tokens_upper_bound(target_req)
        except UnicodeEncodeError as exc:
            # Half of an emoji, for example. No provider could accept it either.
            raise APIError(
                400, "invalid_request", "Request contains invalid Unicode text."
            ) from exc
        call_total_tokens = call_in_tokens + call_output_cap
        if usable_candidates:
            call_inr = max(
                calculate_cost_micro_inr(call_in_tokens, call_output_cap, m, usd_inr)
                for m in usable_candidates
            )
        else:
            call_inr = 0
        res = await active_budget.reserve_team_budget(
            team_id=auth_ctx.team_id,
            budget_micro_inr=auth_ctx.budget_micro_inr,
            token_budget=auth_ctx.token_budget,
            reserve_inr=call_inr,
            reserve_tok=call_total_tokens,
            redis_state=active_redis_state,
        )
        return res, call_in_tokens, call_output_cap

    # 6. Reserve team budget before calling any provider.
    team_reservation, reserve_in_tokens, output_cap = await reserve_team_for_request(req_dict)

    failure_reasons: list[str] = []
    open_breaker_candidates: list[tuple[int, ModelConfig]] = []
    handed_to_stream = False
    team_settled = False

    def spawn_bg(coro: Coroutine[Any, Any, Any]) -> None:
        """Run non-blocking outcome writes in a tracked task drained on shutdown."""
        task = asyncio.create_task(coro)
        if background_tasks is not None:
            background_tasks.add(task)
            task.add_done_callback(background_tasks.discard)

    async def safe_record_success(cand: ModelConfig, dec: BreakerDecision) -> None:
        """Record a provider success in the circuit breaker while Redis is healthy."""
        if not active_redis_state.get("ok", True):
            return
        state, _ = await active_breaker.record_success(cand.provider, cand.id, decision=dec)
        if state == "bypassed" and redis_client is not None and hasattr(redis_client, "register_script"):
            active_redis_state["ok"] = False

    async def safe_record_failure(
        cand: ModelConfig,
        dec: BreakerDecision | None = None,
        *,
        retry_after_s: float | None = None,
        team_id: int | None = None,
        is_chaos: bool = False,
    ) -> None:
        """Record a real or chaos provider failure in the circuit breaker while Redis is healthy."""
        if not active_redis_state.get("ok", True):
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
            active_redis_state["ok"] = False

    async def safe_record_ttft(cand: ModelConfig, ttft_ms: float) -> None:
        """Update the exponential moving average time-to-first-token (ms) in Redis."""
        if not active_redis_state.get("ok", True):
            return
        ok = await record_ttft(redis_client, cand.provider, cand.id, ttft_ms)
        if not ok:
            active_redis_state["ok"] = False

    async def try_candidate(
        candidate: ModelConfig,
        decision: BreakerDecision,
        *,
        platform_res: Reservation | None = None,
        allow_retry: bool = True,
        has_more_candidates: bool = False,
    ) -> Response | None:
        """Attempt one candidate model (plain or streaming) with retries, fallback, and settlement."""
        nonlocal excluded_wait_s, handed_to_stream, team_settled
        adapter = adapters[candidate.provider]
        max_attempts = MAX_ATTEMPTS_PER_MODEL if allow_retry else 1
        platform_settled = False

        try:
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
                        out_text, out_tcs = extract_plain_output(result.payload)
                        final_usage, _estimated = resolve_usage(
                            result.usage,
                            request_dict=req_dict,
                            output_text=out_text,
                            output_tool_calls=out_tcs,
                            truncated=False,
                        )
                        actual_inr = calculate_cost_micro_inr(
                            final_usage.prompt_tokens,
                            final_usage.completion_tokens,
                            candidate,
                            usd_inr,
                        )
                        actual_tok = final_usage.total_tokens

                        team_settled = True
                        spawn_bg(
                            active_budget.settle(
                                team_reservation,
                                actual_inr=actual_inr,
                                actual_tok=actual_tok,
                            )
                        )
                        if platform_res is not None:
                            platform_settled = True
                            spawn_bg(
                                active_budget.settle(
                                    platform_res,
                                    actual_inr=actual_inr,
                                    actual_tok=actual_tok,
                                )
                            )
                        if active_redis_state.get("ok", True):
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
                        if active_redis_state.get("ok", True):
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

                        handed_to_stream = True
                        platform_settled = True  # Ownership transferred to event_stream().

                        async def event_stream(
                            _upstream: AsyncIterator[StreamChunk] = upstream,
                            _buffered: list[StreamChunk] = buffered,
                            _candidate: ModelConfig = candidate,
                            _decision: BreakerDecision = decision,
                            _platform_res: Reservation | None = platform_res,
                        ) -> AsyncIterator[str]:
                            """Send the held-back chunks, then relay the rest as they arrive.

                            Closes the provider connection however the stream ends, including
                            when the client disconnects, and settles budget in a background
                            task so [DONE] is never delayed and cancellation cannot skip it.
                            """
                            outcome_recorded = False
                            completed_cleanly = False
                            last_usage: Usage | None = None
                            text_parts: list[str] = []
                            tool_calls_by_idx: dict[int, dict[str, str]] = {}

                            try:
                                for buffered_chunk in _buffered:
                                    u = _accumulate_stream_chunk(
                                        buffered_chunk, text_parts, tool_calls_by_idx
                                    )
                                    if u is not None:
                                        last_usage = u
                                    if _should_forward_chunk(buffered_chunk, include_usage):
                                        yield f"data: {json.dumps(buffered_chunk.data)}\n\n"

                                while True:
                                    if await raw_request.is_disconnected():
                                        break
                                    rem = deadline - time.monotonic()
                                    if rem <= 0:
                                        if active_redis_state.get("ok", True):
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
                                        completed_cleanly = True
                                        if active_redis_state.get("ok", True):
                                            spawn_bg(safe_record_success(_candidate, _decision))
                                        outcome_recorded = True
                                        yield "data: [DONE]\n\n"
                                        break
                                    except TimeoutError:
                                        if active_redis_state.get("ok", True):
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
                                            if active_redis_state.get("ok", True):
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

                                    u = _accumulate_stream_chunk(
                                        chunk, text_parts, tool_calls_by_idx
                                    )
                                    if u is not None:
                                        last_usage = u
                                    if _should_forward_chunk(chunk, include_usage):
                                        yield f"data: {json.dumps(chunk.data)}\n\n"
                            except asyncio.CancelledError:
                                raise
                            finally:
                                # Settle before closing: a disconnect can cancel the close.
                                out_tcs = [
                                    {"function": tc} for _, tc in sorted(tool_calls_by_idx.items())
                                ]
                                final_usage, _estimated = resolve_usage(
                                    last_usage,
                                    request_dict=req_dict,
                                    output_text="".join(text_parts),
                                    output_tool_calls=out_tcs,
                                    truncated=(not completed_cleanly),
                                )
                                actual_inr = calculate_cost_micro_inr(
                                    final_usage.prompt_tokens,
                                    final_usage.completion_tokens,
                                    _candidate,
                                    usd_inr,
                                )
                                actual_tok = final_usage.total_tokens
                                spawn_bg(
                                    active_budget.settle(
                                        team_reservation,
                                        actual_inr=actual_inr,
                                        actual_tok=actual_tok,
                                    )
                                )
                                if _platform_res is not None:
                                    spawn_bg(
                                        active_budget.settle(
                                            _platform_res,
                                            actual_inr=actual_inr,
                                            actual_tok=actual_tok,
                                        )
                                    )
                                if not outcome_recorded and active_redis_state.get("ok", True):
                                    spawn_bg(
                                        active_breaker.release_probe(
                                            _candidate.provider,
                                            _candidate.id,
                                            decision=_decision,
                                        )
                                    )
                                await _upstream.aclose()

                        return StreamingResponse(
                            event_stream(),
                            status_code=200,
                            media_type="text/event-stream",
                            headers=headers,
                        )

                # Handle ProviderError raised during plain call or before first stream content.
                assert exc is not None
                if exc.kind == "bad_request":
                    if active_redis_state.get("ok", True):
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

                failure_reasons.append(
                    f"{candidate.provider}/{candidate.id}: {exc.kind} ({exc.message})"
                )
                return None

            return None
        finally:
            if platform_res is not None and not platform_settled:
                spawn_bg(active_budget.settle(platform_res, actual_inr=0, actual_tok=0))

    async def reserve_paid_if_needed(
        candidate: ModelConfig,
        *,
        in_tokens: int = reserve_in_tokens,
        out_cap: int = output_cap,
        reasons: list[str] | None = None,
    ) -> tuple[bool, Reservation | None]:
        """Reserve platform daily cap before calling a paid provider. Returns (allowed, res)."""
        target_reasons = reasons if reasons is not None else failure_reasons
        if candidate.provider not in PAID_PROVIDERS:
            return True, None
        if not active_redis_state.get("ok", True):
            target_reasons.append(
                f"{candidate.provider}/{candidate.id}: paid provider skipped (Redis unavailable)"
            )
            return False, None
        cand_reserve_inr = calculate_cost_micro_inr(in_tokens, out_cap, candidate, usd_inr)
        res = await active_budget.reserve_platform_cap(
            reserve_inr=cand_reserve_inr,
            redis_state=active_redis_state,
        )
        if res is None:
            reason = (
                "paid provider skipped (Redis unavailable)"
                if not active_redis_state.get("ok", True)
                else "platform daily cap reached"
            )
            target_reasons.append(f"{candidate.provider}/{candidate.id}: {reason}")
            return False, None
        return True, res

    if schema_spec is not None:
        def add_wait(seconds: float) -> None:
            """Add provider or retry wait time (s) so X-Tomato-Overhead-Ms excludes it."""
            nonlocal excluded_wait_s
            excluded_wait_s += seconds

        schema_ctx = SchemaExecutionContext(
            raw_request=raw_request,
            stream=body.stream,
            candidates=candidates,
            adapters=adapters,
            first_choice_id=first_choice_id,
            deadline=deadline,
            chaos_provider=chaos_provider,
            team_id=auth_ctx.team_id,
            usd_inr=usd_inr,
            redis_client=redis_client,
            redis_state=active_redis_state,
            breaker=active_breaker,
            budget=active_budget,
            spawn_bg=spawn_bg,
            reserve_paid=reserve_paid_if_needed,
            accumulate_chunk=_accumulate_stream_chunk,
            should_retry=_should_retry_error,
            backoff_seconds=_backoff_seconds,
            to_api_error=provider_error_to_api_error,
            add_wait_s=add_wait,
            sleep_fn=sleep_fn,
            rng_fn=rng_fn,
            max_attempts_per_model=MAX_ATTEMPTS_PER_MODEL,
            plain_attempt_cap_s=PLAIN_ATTEMPT_CAP_S,
        )

        async def reserve_for_repair(repair_req: dict[str, Any]) -> Reservation:
            """Reserve a fresh team budget hold before sending the single JSON repair call."""
            res, _, _ = await reserve_team_for_request(repair_req)
            return res

        def build_schema_headers(provider: str, model_id: str, fallback: bool) -> dict[str, str]:
            """Build X-Tomato-* response headers for whichever call produced the final answer."""
            overhead_ms = max(
                0, int(((time.perf_counter() - req_start) - excluded_wait_s) * 1000)
            )
            return _tomato_headers(
                trace_id=trace_id,
                provider=provider,
                model_id=model_id,
                cache_status=cache_status,
                fallback=fallback,
                overhead_ms=overhead_ms,
            )

        return await run_schema_completion(
            schema_spec=schema_spec,
            redacted_request=req_dict,
            stream=body.stream,
            include_usage=include_usage,
            first_reservation=team_reservation,
            execute_call=lambda call_req, call_res: execute_schema_call(
                schema_ctx, call_req, call_res
            ),
            reserve_for_repair=reserve_for_repair,
            build_headers=build_schema_headers,
        )

    try:
        for idx, candidate in enumerate(candidates):
            if deadline - time.monotonic() <= 0:
                failure_reasons.append(
                    f"{candidate.provider}/{candidate.id}: request deadline exceeded"
                )
                break

            if chaos_provider is not None and candidate.provider == chaos_provider:
                if active_redis_state.get("ok", True):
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
                failure_reasons.append(
                    f"{candidate.provider}/{candidate.id}: provider not configured"
                )
                continue

            if active_redis_state.get("ok", True):
                decision = await active_breaker.check(
                    candidate.provider, candidate.id, is_chaos=False
                )
                if decision.redis_failed:
                    active_redis_state["ok"] = False
            else:
                decision = BreakerDecision(allowed=True, state="bypassed")

            if not decision.allowed:
                open_breaker_candidates.append((decision.open_until_ms, candidate))
                failure_reasons.append(
                    f"{candidate.provider}/{candidate.id}: circuit breaker {decision.state}"
                )
                continue

            paid_ok, platform_res = await reserve_paid_if_needed(candidate)
            if not paid_ok:
                if active_redis_state.get("ok", True):
                    spawn_bg(
                        active_breaker.release_probe(
                            candidate.provider, candidate.id, decision=decision
                        )
                    )
                continue

            has_more = any(
                c.provider in adapters and c.provider != chaos_provider
                for c in candidates[idx + 1 :]
            ) or bool(open_breaker_candidates)

            resp = await try_candidate(
                candidate,
                decision,
                platform_res=platform_res,
                allow_retry=True,
                has_more_candidates=has_more,
            )
            if resp is not None:
                return resp

        # If all breakers are open, try the single candidate closest to recovery.
        if open_breaker_candidates and deadline - time.monotonic() > 0:
            open_breaker_candidates.sort(key=lambda item: item[0])
            _until, recovery_candidate = open_breaker_candidates[0]
            paid_ok, platform_res = await reserve_paid_if_needed(recovery_candidate)
            if paid_ok:
                resp = await try_candidate(
                    recovery_candidate,
                    BreakerDecision(allowed=True, state="forced_probe"),
                    platform_res=platform_res,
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
    finally:
        if not handed_to_stream and not team_settled:
            spawn_bg(
                active_budget.settle(
                    team_reservation,
                    actual_inr=0,
                    actual_tok=0,
                )
            )
