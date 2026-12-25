"""Handles one chat completion from rate limits and guardrails to the final response byte.

Called by ``gateway/app.py`` right after API-key authentication. Runs in fixed order:
rate limit -> client JSON schema check -> saved prompt -> PII redaction -> blocked topics
-> read-only budget pre-check -> semantic cache lookup -> budget reservation -> routed provider call
(with retries, circuit breaker, chaos, and fallback within one 90-second shared deadline)
-> optional JSON schema validation and single repair -> budget settlement in ``finally``
-> background cache write and hit/miss/bypass stat update.

Everything after PII redaction (including token estimates, topic classification, and
cache keys) uses only the redacted request. Outcome writes (breaker, TTFT, budget
settlement, cache store/stats) run in tracked background tasks so they never delay the
final byte or ``[DONE]``.
"""

from __future__ import annotations

import asyncio
import json
import random
import time
import uuid
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any

import httpx
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from gateway.auth import AuthContext
from gateway.breaker import CircuitBreaker
from gateway.budget import BudgetManager
from gateway.cache import (
    SemanticCache,
    build_cache_hit_response,
    evaluate_cache_eligibility,
)
from gateway.execution import CallContext, LiveStream, ProviderCall
from gateway.guardrails.pii import redact_request, redact_text
from gateway.guardrails.schema import run_schema_completion, validate_client_response_format
from gateway.guardrails.topics import check_blocked_topics
from gateway.limits import RateLimiter
from gateway.prompts import apply_prompt, load_prompt
from gateway.providers.anthropic import AnthropicAdapter
from gateway.providers.base import TOTAL_TIMEOUT_S, ProviderAdapter, Usage
from gateway.providers.openai_compat import OpenAICompatAdapter
from gateway.router import (
    DEFAULT_ROUTE,
    build_candidate_order,
    fetch_ttft_map,
    parse_chaos_header,
    resolve_route,
)
from gateway.traces import TraceRecorder, trace_replayed_sse_stream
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
    if auth_ctx.pin_model:
        if requested is None:
            raise APIError(400, "invalid_request", "This key needs an exact model ID.", param="model")
        return [requested], requested.id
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


def _spawn_background(
    background_tasks: set[asyncio.Task[Any]] | None,
    coro: Coroutine[Any, Any, Any],
) -> asyncio.Task[Any]:
    """Start a tracked background task so shutdown drains it cleanly."""
    task = asyncio.create_task(coro)
    if background_tasks is not None:
        background_tasks.add(task)
        task.add_done_callback(background_tasks.discard)
    return task


def _build_hit_headers(
    *,
    trace_id: str,
    provider: str,
    model_id: str,
    request_start: float,
    excluded_wait_s: float,
    recorder: TraceRecorder | None = None,
) -> dict[str, str]:
    """Build X-Tomato-* response headers for a semantic cache hit."""
    if recorder is not None:
        overhead_ms = recorder.lock_overhead_ms(excluded_wait_s)
    else:
        elapsed_s = time.perf_counter() - request_start
        overhead_ms = max(0, int((elapsed_s - excluded_wait_s) * 1000))
    return {
        "X-Tomato-Trace-Id": trace_id,
        "X-Tomato-Provider": provider,
        "X-Tomato-Model": model_id,
        "X-Tomato-Cache": "HIT",
        "X-Tomato-Fallback": "false",
        "X-Tomato-Overhead-Ms": str(overhead_ms),
    }


async def handle_chat_completions(
    *,
    raw_request: Request,
    body: ChatCompletionRequest,
    auth_ctx: AuthContext,
    registry: ModelRegistry,
    adapters: dict[str, ProviderAdapter],
    redis_client: Any = None,
    db_pool: Any = None,
    breaker: CircuitBreaker | None = None,
    rate_limiter: RateLimiter | None = None,
    budget_manager: BudgetManager | None = None,
    semantic_cache: SemanticCache | None = None,
    recorder: TraceRecorder | None = None,
    usd_inr: int = 90,
    request_start: float | None = None,
    redis_state: dict[str, bool] | None = None,
    background_tasks: set[asyncio.Task[Any]] | None = None,
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    rng_fn: Callable[[], float] = random.random,
) -> Response:
    """Run one chat request from its first check to its response.

    The order matters. The rate limit is first because it is cheapest. Redaction comes
    before anything that stores or sends the text. A read-only budget pre-check rejects
    teams already at their limit even when cached, and budget is reserved only on a miss
    or bypass so cache hits cost nothing.

    Raises:
        APIError: Any documented client error, such as 429 ``rate_limit_exceeded``, 400
            ``blocked_topic``, 429 ``budget_exceeded`` or 503 ``all_providers_failed``.
    """
    started = request_start if request_start is not None else time.perf_counter()
    deadline = time.monotonic() + TOTAL_TIMEOUT_S
    redis_state = redis_state if redis_state is not None else {"ok": True}
    redis_state.setdefault("ok", True)
    breaker = breaker or CircuitBreaker(redis_client)
    raw_chaos_header = raw_request.headers.get("x-tomato-chaos")
    chaos_provider = parse_chaos_header(raw_chaos_header, set(registry.providers))
    has_chaos_header = chaos_provider is not None or bool((raw_chaos_header or "").strip())

    route, requested_model = resolve_route(body.model, auth_ctx, registry)
    if recorder is not None:
        recorder.set_request_meta(requested_model=body.model, is_stream=body.stream)
        recorder.set_route(route.name, route.policy)

    # 1. Cheap checks that need no provider.
    limiter = rate_limiter or RateLimiter(redis_client)
    await limiter.check(auth_ctx.key_id, auth_ctx.rpm, redis_state=redis_state)
    schema_spec = validate_client_response_format(body.response_format)

    # Fill in a saved prompt before redaction, so its variables are redacted too.
    variables_text = ""
    if body.prompt is not None:
        prompt = await load_prompt(
            body.prompt, redis_client=redis_client, db_pool=db_pool, redis_state=redis_state
        )
        if recorder is not None:
            recorder.set_prompt(prompt.name, prompt.version)
        variables_text = "\n".join(str(value) for value in body.prompt.variables.values())
        body = apply_prompt(body, prompt)

    # 2. Remove personal data. Only the redacted request is used from here on.
    request, pii_redacted = redact_request(body.model_dump(exclude_none=True))
    if recorder is not None:
        recorder.set_redacted_request(request)
    topic_request = request
    if variables_text:
        # The topic check reads only user messages, but variables can hold customer text.
        variables_message = {"role": "user", "content": redact_text(variables_text)}
        topic_request = {**request, "messages": [*request["messages"], variables_message]}
    topic_result = await check_blocked_topics(
        redacted_request=topic_request,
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
    if recorder is not None:
        recorder.excluded_wait_s = topic_result.classifier_wait_s

    # 3. Read-only budget pre-check (reserves nothing; 429 even if cached).
    active_budget = budget_manager or BudgetManager(redis_client, db_pool=db_pool)
    await active_budget.check_team_budget(
        team_id=auth_ctx.team_id,
        budget_micro_inr=auth_ctx.budget_micro_inr,
        token_budget=auth_ctx.token_budget,
        redis_state=redis_state,
    )

    # 4. Semantic cache lookup before reserving budget or calling any provider.
    bypass_cache = raw_request.headers.get("x-tomato-cache", "").strip().lower() == "bypass"
    include_usage = bool(body.stream_options and body.stream_options.include_usage)
    default_emb_model = (
        registry.embeddings.model if registry.embeddings is not None else "gemini-embedding-2"
    )
    cache = semantic_cache or SemanticCache(
        redis_client=redis_client,
        db_pool=db_pool,
        embedding_model_name=default_emb_model,
    )
    cache_plan = evaluate_cache_eligibility(
        redacted_request=request,
        auth_ctx=auth_ctx,
        route=route,
        known_model=requested_model,
        pii_redacted=pii_redacted,
        chaos_provider=chaos_provider or ("chaos" if has_chaos_header else None),
        bypass_header=bypass_cache,
        embedding_model=cache.embedding_model_name,
    )
    lookup = await cache.lookup(
        cache_plan,
        auth_ctx=auth_ctx,
        redis_state=redis_state,
        registry=registry,
        adapters=adapters,
        breaker=breaker,
        chaos_provider=chaos_provider,
        request_deadline=deadline,
    )
    trace_id = recorder.trace_id if recorder is not None else f"tr_{uuid.uuid4().hex[:16]}"
    excluded_wait_s = topic_result.classifier_wait_s + lookup.embedding_wait_s
    if recorder is not None:
        recorder.excluded_wait_s = excluded_wait_s
        recorder.cache_status = lookup.status
    _spawn_background(background_tasks, cache.record_stat(auth_ctx.team_id, lookup.status))

    if lookup.status == "HIT" and lookup.answer is not None:
        if recorder is not None:
            recorder.set_winner(
                provider=lookup.answer.provider,
                model=lookup.answer.model,
                fallback=False,
                cache_status="HIT",
            )
        hit_headers = _build_hit_headers(
            trace_id=trace_id,
            provider=lookup.answer.provider,
            model_id=lookup.answer.model,
            request_start=started,
            excluded_wait_s=excluded_wait_s,
            recorder=recorder,
        )
        hit_resp = build_cache_hit_response(
            lookup.answer,
            stream=body.stream,
            include_usage=include_usage,
            headers=hit_headers,
        )
        if isinstance(hit_resp, StreamingResponse):
            hit_resp.body_iterator = trace_replayed_sse_stream(
                hit_resp.body_iterator,  # type: ignore[arg-type]
                recorder=recorder,
                raw_request=raw_request,
                response_text=lookup.answer.content,
            )
            return hit_resp
        if recorder is not None:
            recorder.finish(status=200, response_text=lookup.answer.content)
        return hit_resp

    # 5. Choose models, then reserve the highest possible cost.
    candidates, first_choice_id = await _choose_candidates(
        body.model, auth_ctx, registry, adapters, redis_client, redis_state
    )
    output_cap, client_sent_none = resolve_output_cap(request)
    if client_sent_none:
        # Without a cap, the real cost could be higher than the reservation.
        request["max_tokens"] = output_cap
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
        trace_id=trace_id,
        cache_status=lookup.status,
        redis_client=redis_client,
        redis_state=redis_state,
        breaker=breaker,
        budget=active_budget,
        background_tasks=background_tasks,
        sleep_fn=sleep_fn,
        rng_fn=rng_fn,
        excluded_wait_s=excluded_wait_s,
        recorder=recorder,
    )
    hold = await ctx.reserve_team(request)

    store_callback = None
    if cache_plan.eligible:

        async def _store_in_background(
            content: str,
            provider: str,
            model_id: str,
            usage: Usage,
            finish_reason: str | None,
            tool_calls: list[dict[str, Any]],
        ) -> None:
            await cache.store(
                cache_plan,
                team_id=auth_ctx.team_id,
                ttl_s=auth_ctx.cache_ttl_s,
                content=content,
                provider=provider,
                model=model_id,
                usage=usage,
                finish_reason=finish_reason,
                tool_calls=tool_calls,
                embedding=lookup.embedding,
            )

        store_callback = _store_in_background

    # 6. Call a provider and send its answer.
    if schema_spec is not None:
        return await run_schema_completion(
            ctx,
            schema_spec,
            request,
            hold,
            stream=body.stream,
            include_usage=include_usage,
            on_valid_answer=store_callback,
        )
    answer = await ProviderCall(ctx, request, hold, stream=body.stream).run()
    if isinstance(answer, LiveStream):
        headers = ctx.headers(
            answer.model.provider, answer.model.id, fallback=answer.fallback
        )
        return StreamingResponse(
            answer.events(include_usage=include_usage, on_complete=store_callback),
            status_code=200,
            media_type="text/event-stream",
            headers=headers,
        )
    if recorder is not None:
        recorder.set_winner(
            provider=answer.provider, model=answer.model, fallback=answer.fallback
        )
    if answer.disconnected:
        if recorder is not None:
            recorder.finish(
                status=499,
                error_code="client_disconnected",
                response_text=answer.output_text or None,
            )
        return Response(status_code=499, headers={"X-Tomato-Trace-Id": trace_id})
    if store_callback is not None:
        ctx.spawn(
            store_callback(
                answer.output_text,
                answer.provider,
                answer.model,
                answer.usage,
                answer.finish_reason,
                answer.tool_calls,
            )
        )
    headers = ctx.headers(answer.provider, answer.model, fallback=answer.fallback)
    if recorder is not None:
        resp_text = answer.output_text
        if not resp_text and answer.tool_calls:
            resp_text = json.dumps(answer.tool_calls, ensure_ascii=False)
        recorder.finish(status=200, response_text=resp_text or None)
    return JSONResponse(
        status_code=200,
        content=answer.payload,
        headers=headers,
    )
