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
import random
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.auth import AuthContext
from gateway.breaker import CircuitBreaker
from gateway.budget import BudgetManager
from gateway.execution import CallContext, LiveStream, ProviderCall
from gateway.guardrails.pii import redact_request
from gateway.guardrails.schema import run_schema_completion, validate_client_response_format
from gateway.guardrails.topics import check_blocked_topics
from gateway.limits import RateLimiter
from gateway.providers.anthropic import AnthropicAdapter
from gateway.providers.base import TOTAL_TIMEOUT_S, ProviderAdapter
from gateway.providers.openai_compat import OpenAICompatAdapter
from gateway.router import (
    DEFAULT_ROUTE,
    build_candidate_order,
    fetch_ttft_map,
    parse_chaos_header,
    resolve_route,
)
from gateway.usage import resolve_output_cap
from shared.config import Settings
from shared.models import ModelConfig, ModelRegistry
from shared.schemas import APIError, ChatCompletionRequest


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


async def _choose_candidates(
    requested_name: str,
    auth_ctx: AuthContext,
    registry: ModelRegistry,
    adapters: dict[str, ProviderAdapter],
    redis_client: Any,
    redis_state: dict[str, bool],
) -> tuple[list[ModelConfig], str]:
    """Return the models to try in order, and the ID that counts as the first choice.

    A model requested by name stays the first choice even if its provider has no key, so
    the client is told that another model answered.

    Raises:
        APIError: 503 if the team's route allows no known model.
    """
    route, requested = resolve_route(requested_name, auth_ctx, registry)
    ttft_ms: dict[tuple[str, str], float] = {}
    if route.policy == "fastest" and redis_state["ok"]:
        ttft_ms, redis_state["ok"] = await fetch_ttft_map(redis_client, registry)
    candidates = build_candidate_order(route, requested, registry, ttft_ms)
    if not candidates:
        raise APIError(
            503, "all_providers_failed", "All providers failed: no eligible models in route."
        )
    if requested is not None:
        return candidates, requested.id
    configured = [model for model in candidates if model.provider in adapters]
    return candidates, (configured or candidates)[0].id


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
    """Run one chat request from its first check to its response.

    The order matters. The rate limit is first because it is cheapest. Redaction comes
    before anything that stores or sends the text. Budget is reserved last, so a refused
    request never holds any.

    Raises:
        APIError: Any documented client error, such as 429 ``rate_limit_exceeded``, 400
            ``blocked_topic``, 429 ``budget_exceeded`` or 503 ``all_providers_failed``.
    """
    started = request_start if request_start is not None else time.perf_counter()
    deadline = time.monotonic() + TOTAL_TIMEOUT_S
    redis_state = redis_state if redis_state is not None else {"ok": True}
    redis_state.setdefault("ok", True)
    breaker = breaker or CircuitBreaker(redis_client)
    chaos_provider = parse_chaos_header(
        raw_request.headers.get("x-tomato-chaos"), set(registry.providers)
    )

    # 1. Cheap checks that need no provider.
    limiter = rate_limiter or RateLimiter(redis_client)
    await limiter.check(auth_ctx.key_id, auth_ctx.rpm, redis_state=redis_state)
    schema_spec = validate_client_response_format(body.response_format)

    # 2. Remove personal data. Only the redacted request is used from here on.
    request, _pii_redacted = redact_request(body.model_dump(exclude_none=True))
    topic_result = await check_blocked_topics(
        redacted_request=request,
        blocked_topics=auth_ctx.blocked_topics,
        team_id=auth_ctx.team_id,
        registry=registry,
        adapters=adapters,
        breaker=breaker,
        redis_client=redis_client,
        redis_state=redis_state,
        chaos_provider=chaos_provider,
        request_deadline=deadline,
    )

    # 3. Choose models, then reserve the highest possible cost.
    candidates, first_choice_id = await _choose_candidates(
        body.model, auth_ctx, registry, adapters, redis_client, redis_state
    )
    output_cap, client_sent_none = resolve_output_cap(request)
    if client_sent_none:
        # Without a cap, the real cost could be higher than the reservation.
        request["max_tokens"] = output_cap
    bypass_cache = raw_request.headers.get("x-tomato-cache", "").strip().lower() == "bypass"
    ctx = CallContext(
        raw_request=raw_request,
        candidates=candidates,
        adapters=adapters,
        first_choice_id=first_choice_id,
        chaos_provider=chaos_provider,
        team_id=auth_ctx.team_id,
        budget_micro_inr=auth_ctx.budget_micro_inr,
        token_budget=auth_ctx.token_budget,
        usd_inr=usd_inr,
        deadline=deadline,
        request_start=started,
        trace_id=f"tr_{uuid.uuid4().hex[:16]}",
        cache_status="BYPASS" if bypass_cache else "MISS",
        redis_client=redis_client,
        redis_state=redis_state,
        breaker=breaker,
        budget=budget_manager or BudgetManager(redis_client),
        background_tasks=background_tasks,
        sleep_fn=sleep_fn,
        rng_fn=rng_fn,
        excluded_wait_s=topic_result.classifier_wait_s,
    )
    hold = await ctx.reserve_team(request)

    # 4. Call a provider and send its answer.
    include_usage = bool(body.stream_options and body.stream_options.include_usage)
    if schema_spec is not None:
        return await run_schema_completion(
            ctx, schema_spec, request, hold, stream=body.stream, include_usage=include_usage
        )
    answer = await ProviderCall(ctx, request, hold, stream=body.stream).run()
    if isinstance(answer, LiveStream):
        return StreamingResponse(
            answer.events(include_usage=include_usage),
            status_code=200,
            media_type="text/event-stream",
            headers=ctx.headers(answer.model.provider, answer.model.id, fallback=answer.fallback),
        )
    if answer.disconnected:
        return Response(status_code=499)
    return JSONResponse(
        status_code=200,
        content=answer.payload,
        headers=ctx.headers(answer.provider, answer.model, fallback=answer.fallback),
    )
