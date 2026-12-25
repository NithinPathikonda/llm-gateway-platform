"""Model routing, policy ordering, provider diversity, TTFT tracking, and chaos parsing.

Called by ``gateway/pipeline.py`` after guardrails to turn a requested model name or
``route:<name>`` into an ordered list of candidate models, and by ``gateway/guardrails/topics.py``
to interleave classifier candidates across providers.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from gateway.auth import AuthContext, RouteConfig
from shared.models import ModelConfig, ModelRegistry

logger = logging.getLogger(__name__)

DEFAULT_ROUTE = RouteConfig(id=0, name="default", policy="cheapest", allowed_models=None)
TTFT_EMA_ALPHA = 0.3
TTFT_TTL_S = 3600
REDIS_OP_TIMEOUT_S = 0.25


def parse_chaos_header(header_value: str | None, valid_providers: set[str]) -> str | None:
    """Parse ``X-Tomato-Chaos: fail-provider=<name>`` and ignore unknown provider names."""
    if not header_value:
        return None
    for directive in header_value.split(","):
        part = directive.strip()
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        if key.strip().lower() == "fail-provider":
            provider = value.strip().lower()
            if provider in valid_providers:
                return provider
    return None


def resolve_route(
    requested_model: str,
    auth_ctx: AuthContext,
    registry: ModelRegistry,
) -> tuple[RouteConfig, ModelConfig | None]:
    """Resolve the active team route and optional explicitly requested model.

    Rules:
    - Known model ID -> try that model first, then fall back using the team's default route.
    - ``route:<name>`` -> that named team route; if unknown, fall back to the team's default route.
    - Anything else (including ``auto``) -> the team's default route.
    """
    default_route = DEFAULT_ROUTE
    if auth_ctx.routes:
        if auth_ctx.default_route_id is not None:
            for r in auth_ctx.routes:
                if r.id == auth_ctx.default_route_id:
                    default_route = r
                    break
            else:
                default_route = auth_ctx.routes[0]
        else:
            default_route = auth_ctx.routes[0]

    known = registry.get_model(requested_model)
    if known is not None:
        return default_route, known

    if requested_model.startswith("route:"):
        route_name = requested_model[len("route:") :].strip()
        for r in auth_ctx.routes:
            if r.name == route_name:
                return r, None

    return default_route, None


def interleave_by_provider(models: list[ModelConfig]) -> list[ModelConfig]:
    """Reorder candidates so consecutive attempts prefer a different provider.

    Preserves relative policy order within each provider and keeps the first-choice
    model at index 0.
    """
    if len(models) <= 2:
        return list(models)

    ordered: list[ModelConfig] = [models[0]]
    remaining = list(models[1:])
    while remaining:
        last_provider = ordered[-1].provider
        picked_idx = 0
        for idx, candidate in enumerate(remaining):
            if candidate.provider != last_provider:
                picked_idx = idx
                break
        ordered.append(remaining.pop(picked_idx))
    return ordered


def build_candidate_order(
    route: RouteConfig,
    requested_model: ModelConfig | None,
    registry: ModelRegistry,
    ttft_ms_by_key: dict[tuple[str, str], float] | None = None,
) -> list[ModelConfig]:
    """Return ordered candidate models for a request.

    - ``allowed_models`` limits both primary selection and fallback.
    - ``best_only`` models are used only by policy ``best`` or when requested by name.
    - Fallback order prefers a different provider next.
    - Models with ``quality_rank`` 0 come last under every policy, because their speed and
      quality change from one request to the next. Naming one still puts it first.
    """
    ttft_map = ttft_ms_by_key or {}
    allowed_set = set(route.allowed_models) if route.allowed_models is not None else None

    pool: list[ModelConfig] = []
    for m in registry.models:
        if allowed_set is not None and m.id not in allowed_set:
            continue
        if m.best_only and route.policy != "best":
            continue
        if requested_model is not None and m.id == requested_model.id:
            continue
        pool.append(m)

    if route.policy == "best":
        pool.sort(key=lambda m: (-m.quality_rank, m.cheapest_score))
    elif route.policy == "fastest":
        pool.sort(
            key=lambda m: (
                ttft_map.get((m.provider, m.id), float(m.default_ttft_ms)),
                m.cheapest_score,
            )
        )
    else:  # "cheapest" (default)
        pool.sort(key=lambda m: (m.cheapest_score, m.default_ttft_ms))

    last_resort = [m for m in pool if m.quality_rank == 0]
    ranked = [m for m in pool if m.quality_rank != 0]
    if requested_model is not None:
        ranked.insert(0, requested_model)
    return [*interleave_by_provider(ranked), *last_resort]


async def fetch_ttft_map(
    redis_client: Any,
    registry: ModelRegistry,
) -> tuple[dict[tuple[str, str], float], bool]:
    """Read recent per-(provider, model) TTFT averages from Redis (250 ms cap).

    Returns ``(ttft_map, redis_ok)`` so callers can skip Redis for the rest of the
    request after one failure.
    """
    if redis_client is None or not registry.models:
        return {}, True
    keys = [f"ttft:{m.provider}:{m.id}" for m in registry.models]
    try:
        async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
            values = await redis_client.mget(keys)
    except Exception as exc:  # noqa: BLE001 - fall back to seeded defaults if Redis is down/slow
        logger.warning("TTFT lookup skipped (Redis %s)", type(exc).__name__)
        return {}, False

    result: dict[tuple[str, str], float] = {}
    for model, raw in zip(registry.models, values, strict=False):
        if raw is not None:
            try:
                result[(model.provider, model.id)] = float(raw)
            except (TypeError, ValueError):
                pass
    return result, True


async def record_ttft(
    redis_client: Any,
    provider: str,
    model_id: str,
    ttft_ms: float,
) -> bool:
    """Update the exponential moving average TTFT in Redis (250 ms cap). Returns redis_ok."""
    if redis_client is None or ttft_ms < 0:
        return True
    key = f"ttft:{provider}:{model_id}"
    try:
        async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
            prev_raw = await redis_client.get(key)
            if prev_raw is not None:
                avg = TTFT_EMA_ALPHA * ttft_ms + (1.0 - TTFT_EMA_ALPHA) * float(prev_raw)
            else:
                avg = ttft_ms
            await redis_client.set(key, f"{avg:.2f}", ex=TTFT_TTL_S)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("TTFT update skipped (Redis %s)", type(exc).__name__)
        return False
