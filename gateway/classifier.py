"""Shared free-tier LLM classifier runner for platform-cost checks.

Used by ``gateway/guardrails/topics.py`` (blocked-topic classification) and
``gateway/cache.py`` (semantic-cache paraphrase equivalence verification).

Calls are a platform cost (never charged to the caller's team budget), never use
``PAID_PROVIDERS``, interleave candidates across providers with ``quality_rank == 0``
models last, honour ``X-Tomato-Chaos`` and circuit breakers, and exclude upstream
wait time from ``X-Tomato-Overhead-Ms``.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from typing import Any, TypeVar

from gateway.breaker import BreakerDecision, CircuitBreaker, should_count_error
from gateway.providers.base import ProviderAdapter, ProviderError
from gateway.router import interleave_by_provider
from gateway.usage import extract_plain_output
from shared.config import PAID_PROVIDERS
from shared.models import ModelConfig, ModelRegistry

T = TypeVar("T")


def build_classifier_candidates(
    registry: ModelRegistry,
    adapters: dict[str, ProviderAdapter],
    *,
    min_quality_rank: int = 0,
) -> list[ModelConfig]:
    """Order free-tier classifier models: never PAID, cheapest first, quality_rank 0 last.

    Models ranked below ``min_quality_rank`` are left out.
    """
    primary: list[ModelConfig] = []
    rank_zero: list[ModelConfig] = []

    for model in registry.models:
        if model.provider in PAID_PROVIDERS:
            continue
        if model.provider not in adapters:
            continue
        if model.quality_rank < min_quality_rank:
            continue
        if model.quality_rank == 0:
            rank_zero.append(model)
        else:
            primary.append(model)

    primary.sort(key=lambda m: (m.cheapest_score, m.default_ttft_ms))
    rank_zero.sort(key=lambda m: (m.cheapest_score, m.default_ttft_ms))
    return [*interleave_by_provider(primary), *rank_zero]


async def run_free_tier_classifier(
    request_payload: dict[str, Any],
    *,
    parse_output: Callable[[str], T | None],
    team_id: int,
    registry: ModelRegistry,
    adapters: dict[str, ProviderAdapter],
    breaker: CircuitBreaker,
    redis_state: dict[str, bool],
    chaos_provider: str | None = None,
    deadline: float,
    min_quality_rank: int = 0,
) -> tuple[T | None, float]:
    """Query free-tier models in candidate order until one returns a parseable verdict.

    Args:
        request_payload: OpenAI-style chat completion dict to pass to ``adapter.complete``.
        parse_output: Parses the model's text reply; returns ``None`` when unclear so the
            next free candidate is tried, or a non-None value (including ``False``) when
            the reply is definitive.
        team_id: Caller team ID, used only to isolate chaos circuit-breaker keys.
        registry: Model catalog.
        adapters: Configured provider adapters.
        breaker: Shared circuit breaker.
        redis_state: Request-scoped ``{"ok": bool}`` flag updated if Redis fails.
        chaos_provider: Optional provider forced to fail by ``X-Tomato-Chaos``.
        deadline: ``time.monotonic()`` timestamp after which no work may continue.
        min_quality_rank: Lowest ``quality_rank`` allowed to give a verdict.

    Returns:
        ``(verdict_or_none, upstream_wait_seconds)``. Never raises ``ProviderError`` or
        ``TimeoutError``; if every candidate fails or no free model is configured,
        returns ``(None, wait_s)``.
    """
    candidates = build_classifier_candidates(
        registry, adapters, min_quality_rank=min_quality_rank
    )
    if not candidates:
        return None, 0.0

    wait_s = 0.0
    open_breaker_candidates: list[tuple[int, ModelConfig]] = []

    async def try_candidate(
        candidate: ModelConfig,
        decision: BreakerDecision,
        *,
        is_last: bool = True,
    ) -> T | None:
        nonlocal wait_s
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            await breaker.release_probe(candidate.provider, candidate.id, decision=decision)
            return None

        adapter = adapters[candidate.provider]
        wait_start = time.perf_counter()
        try:
            # Leave half the remaining budget for a fallback provider when more remain.
            async with asyncio.timeout(remaining if is_last else remaining / 2):
                result = await adapter.complete(request_payload, candidate)
        except asyncio.CancelledError:
            await breaker.release_probe(candidate.provider, candidate.id, decision=decision)
            raise
        except TimeoutError:
            wait_s += time.perf_counter() - wait_start
            # Short check caps (2-5 s) do not prove the provider is unhealthy for normal chat.
            await breaker.release_probe(candidate.provider, candidate.id, decision=decision)
            return None
        except ProviderError as exc:
            wait_s += time.perf_counter() - wait_start
            if should_count_error(exc) and redis_state.get("ok", True):
                await breaker.record_failure(
                    candidate.provider,
                    candidate.id,
                    decision=decision,
                    retry_after_s=exc.retry_after,
                )
            else:
                await breaker.release_probe(candidate.provider, candidate.id, decision=decision)
            return None

        wait_s += time.perf_counter() - wait_start
        out_text, _ = extract_plain_output(result.payload)
        parsed = parse_output(out_text)
        if parsed is None:
            await breaker.release_probe(candidate.provider, candidate.id, decision=decision)
            return None
        if redis_state.get("ok", True):
            await breaker.record_success(candidate.provider, candidate.id, decision=decision)
        return parsed

    verdict: T | None = None

    for index, candidate in enumerate(candidates):
        if deadline - time.monotonic() <= 0:
            break

        if chaos_provider is not None and candidate.provider == chaos_provider:
            if redis_state.get("ok", True):
                await breaker.record_failure(
                    candidate.provider,
                    candidate.id,
                    team_id=team_id,
                    is_chaos=True,
                )
            continue

        if redis_state.get("ok", True):
            decision = await breaker.check(candidate.provider, candidate.id, is_chaos=False)
            if decision.redis_failed:
                redis_state["ok"] = False
        else:
            decision = BreakerDecision(allowed=True, state="bypassed")

        if not decision.allowed:
            open_breaker_candidates.append((decision.open_until_ms, candidate))
            continue

        verdict = await try_candidate(
            candidate, decision, is_last=index == len(candidates) - 1
        )
        if verdict is not None:
            break

    # If all free classifier breakers were open, probe the single one closest to recovery.
    if verdict is None and open_breaker_candidates and deadline - time.monotonic() > 0:
        open_breaker_candidates.sort(key=lambda item: item[0])
        _until, recovery_candidate = open_breaker_candidates[0]
        verdict = await try_candidate(
            recovery_candidate,
            BreakerDecision(allowed=True, state="forced_probe"),
        )

    return verdict, wait_s
