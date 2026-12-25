"""Runs one provider call: tries each candidate model in turn until one answers.

Used by ``gateway/pipeline.py`` for normal answers and by ``gateway/guardrails/schema.py``
for JSON answers, so retries, fallback and charging are written only once. By the time
this runs, the request has been redacted and its highest possible cost is reserved.

For each candidate: check its circuit breaker, reserve the daily cap if the provider costs
real money, call it, and retry once if the failure looks temporary. If it still fails, move
to the next candidate. A stream may only move on before its first text reaches the client,
because after that the client has already received HTTP 200 and part of an answer.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from gateway.breaker import BreakerDecision, CircuitBreaker, should_count_error
from gateway.budget import BudgetManager, Reservation
from gateway.providers.base import (
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    Usage,
    chunk_has_content,
)
from gateway.router import record_ttft
from gateway.traces import TraceRecorder, map_error_kind_to_outcome
from gateway.usage import (
    StreamMeter,
    calculate_cost_micro_inr,
    extract_plain_output,
    reserve_input_tokens_upper_bound,
    resolve_output_cap,
    resolve_usage,
)
from shared.config import PAID_PROVIDERS
from shared.models import ModelConfig
from shared.schemas import APIError, error_payload

MAX_ATTEMPTS_PER_MODEL = 2
PLAIN_ATTEMPT_CAP_S = 45.0
# How often to check whether the client has left while a provider is silent.
DISCONNECT_POLL_S = 0.5
# Other failures, such as a timeout or a rejected key, go straight to the next candidate.
RETRYABLE_ERROR_KINDS: frozenset[str] = frozenset({"rate_limit", "server_error", "connection"})


class ClientDisconnected(Exception):
    """The client closed the connection before we sent HTTP 200."""


@dataclass
class TeamHold:
    """Budget reserved for one provider call, with the token limits it was based on."""

    reservation: Reservation
    input_tokens: int
    output_cap: int


@dataclass
class CallContext:
    """Everything the provider calls of one client request share.

    Created once per request by ``gateway/pipeline.py``. A JSON request may make two calls,
    an answer and a repair, with the same context.

    Attributes:
        deadline: ``time.monotonic()`` value after which no more work may start.
        redis_state: ``{"ok": False}`` after a Redis failure, so later steps skip Redis.
        excluded_wait_s: Time spent waiting for providers, left out of our own overhead.
    """

    raw_request: Request
    candidates: list[ModelConfig]
    adapters: dict[str, ProviderAdapter]
    first_choice_id: str
    chaos_provider: str | None
    team_id: int
    budget_micro_inr: int
    token_budget: int | None
    usd_inr: int
    deadline: float
    request_start: float
    trace_id: str
    cache_status: str
    redis_client: Any
    redis_state: dict[str, bool]
    breaker: CircuitBreaker
    budget: BudgetManager
    background_tasks: set[asyncio.Task[Any]] | None
    sleep_fn: Callable[[float], Awaitable[Any]]
    rng_fn: Callable[[], float]
    excluded_wait_s: float = 0.0
    recorder: TraceRecorder | None = None

    @property
    def redis_ok(self) -> bool:
        """Return False once any Redis operation has failed during this request."""
        return self.redis_state.get("ok", True)

    def remaining_s(self) -> float:
        """Return the seconds left before the request's deadline."""
        return self.deadline - time.monotonic()

    def is_usable(self, model: ModelConfig) -> bool:
        """Return True if the model's provider has a key and is not failed by chaos."""
        return model.provider in self.adapters and model.provider != self.chaos_provider

    def spawn(self, coro: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
        """Run work that must not delay or be cancelled with the response.

        The task is tracked, so shutdown waits for it to finish.
        """
        task = asyncio.create_task(coro)
        if self.background_tasks is not None:
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)
        return task

    def headers(self, provider: str, model_id: str, *, fallback: bool) -> dict[str, str]:
        """Build the X-Tomato-* headers that show how the request was handled."""
        if self.recorder is not None:
            overhead_ms = self.recorder.lock_overhead_ms(self.excluded_wait_s)
        else:
            elapsed_s = time.perf_counter() - self.request_start
            overhead_ms = max(0, int((elapsed_s - self.excluded_wait_s) * 1000))
        return {
            "X-Tomato-Trace-Id": self.trace_id,
            "X-Tomato-Provider": provider,
            "X-Tomato-Model": model_id,
            "X-Tomato-Cache": self.cache_status,
            "X-Tomato-Fallback": "true" if fallback else "false",
            "X-Tomato-Overhead-Ms": str(overhead_ms),
        }

    async def reserve_team(self, request: dict[str, Any]) -> TeamHold:
        """Reserve the highest possible cost of one call from the team's budget.

        The price is that of the most expensive usable candidate, because fallback may
        end up there.

        Raises:
            APIError: 429 if the budget cannot cover it, 400 for invalid Unicode text.
        """
        output_cap, _ = resolve_output_cap(request)
        try:
            input_tokens = reserve_input_tokens_upper_bound(request)
        except UnicodeEncodeError as exc:
            # Half of an emoji, for example. No provider could accept it either.
            raise APIError(
                400, "invalid_request", "Request contains invalid Unicode text."
            ) from exc
        highest_cost = max(
            (
                calculate_cost_micro_inr(input_tokens, output_cap, model, self.usd_inr)
                for model in self.candidates
                if self.is_usable(model)
            ),
            default=0,
        )
        reservation = await self.budget.reserve_team_budget(
            team_id=self.team_id,
            budget_micro_inr=self.budget_micro_inr,
            token_budget=self.token_budget,
            reserve_inr=highest_cost,
            reserve_tok=input_tokens + output_cap,
            redis_state=self.redis_state,
        )
        return TeamHold(reservation, input_tokens, output_cap)

    def _note_breaker_state(self, state: str) -> None:
        """Skip Redis from now on if the breaker could not reach it."""
        if state == "bypassed" and hasattr(self.redis_client, "register_script"):
            self.redis_state["ok"] = False

    async def record_success(self, model: ModelConfig, decision: BreakerDecision) -> None:
        """Tell the circuit breaker that the model answered."""
        if self.redis_ok:
            state, _ = await self.breaker.record_success(
                model.provider, model.id, decision=decision
            )
            self._note_breaker_state(state)

    async def record_failure(
        self,
        model: ModelConfig,
        decision: BreakerDecision | None = None,
        *,
        retry_after_s: float | None = None,
        is_chaos: bool = False,
    ) -> None:
        """Tell the circuit breaker that the model failed.

        Chaos failures are counted per team, so a test cannot block other teams.
        """
        if self.redis_ok:
            state, _ = await self.breaker.record_failure(
                model.provider,
                model.id,
                decision=decision,
                retry_after_s=retry_after_s,
                team_id=self.team_id if is_chaos else None,
                is_chaos=is_chaos,
            )
            self._note_breaker_state(state)

    async def record_first_token(self, model: ModelConfig, ttft_ms: float) -> None:
        """Save how quickly the model started answering, for the ``fastest`` policy."""
        if self.redis_ok and not await record_ttft(
            self.redis_client, model.provider, model.id, ttft_ms
        ):
            self.redis_state["ok"] = False

    async def release_probe(self, model: ModelConfig, decision: BreakerDecision) -> None:
        """Give back a circuit breaker's test slot without recording a result."""
        if self.redis_ok:
            await self.breaker.release_probe(model.provider, model.id, decision=decision)


@dataclass
class CollectedCallResult:
    """A finished provider call.

    Attributes:
        output_text: The visible answer, without hidden reasoning.
        payload: The provider's response body, for a plain call.
        buffered_chunks: Every chunk received, for a stream that was collected first.
        invalid_json_error: Set when the provider itself reported that the model wrote bad
            JSON. ``failed_generation`` is then what the model wrote, if known.
        disconnected: True if the client left before the answer was complete.
        settlement: The task charging the team for this call.
    """

    provider: str
    model: str
    fallback: bool
    usage: Usage
    output_text: str
    tool_calls: list[dict[str, Any]]
    payload: dict[str, Any] | None = None
    buffered_chunks: list[StreamChunk] | None = None
    finish_reason: str | None = None
    invalid_json_error: str | None = None
    failed_generation: str | None = None
    disconnected: bool = False
    settlement: asyncio.Task[Any] | None = field(default=None, repr=False)


def _answer_text(chunks: list[StreamChunk]) -> str:
    """Join the visible answer from a buffered stream, leaving out hidden reasoning.

    The text collected for charging includes reasoning, because providers bill for it.
    Validating that text would reject good JSON.
    """
    return "".join(
        choice["delta"]["content"]
        for chunk in chunks
        for choice in chunk.data.get("choices") or []
        if isinstance(choice.get("delta"), dict)
        and isinstance(choice["delta"].get("content"), str)
    )


def _extract_plain_finish_reason(payload: dict[str, Any]) -> str | None:
    """Return the first choice's finish_reason from a non-streaming completion payload."""
    choices = payload.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        reason = choices[0].get("finish_reason")
        return str(reason) if reason is not None else None
    return None


def _extract_stream_finish_reason(chunks: list[StreamChunk]) -> str | None:
    """Return the last non-None finish_reason seen across buffered stream chunks."""
    finish_reason: str | None = None
    for chunk in chunks:
        for choice in chunk.data.get("choices") or []:
            if isinstance(choice, dict) and choice.get("finish_reason") is not None:
                finish_reason = str(choice["finish_reason"])
    return finish_reason


def provider_error_to_api_error(exc: ProviderError) -> APIError:
    """Convert a provider failure into the error our client sees.

    A request the provider rejected as invalid (400/422) becomes 400, because the caller
    must fix it. Every other failure becomes 503, because the caller did nothing wrong.
    """
    if exc.kind == "bad_request":
        return APIError(400, "invalid_request", f"{exc.provider}: {exc.message}")
    return APIError(
        503,
        "all_providers_failed",
        f"Provider {exc.provider} failed ({exc.kind}): {exc.message}",
    )


def _should_retry(exc: ProviderError, decision: BreakerDecision) -> bool:
    """Return True if trying the same model again soon could work."""
    if decision.is_probe or exc.kind not in RETRYABLE_ERROR_KINDS:
        return False
    if exc.kind == "rate_limit":
        # Another provider is faster than waiting, unless the wait is very short.
        return exc.retry_after is not None and exc.retry_after <= 1.0
    return True


def _backoff_seconds(exc: ProviderError, attempt: int, rng_fn: Callable[[], float]) -> float:
    """Return how long to wait before a retry.

    The wait is random so that many failed requests do not all retry at the same moment.
    """
    if exc.kind == "rate_limit" and exc.retry_after is not None:
        return max(0.0, exc.retry_after)
    return max(0.0, rng_fn() * (0.2 * (2**attempt)))


class ProviderCall:
    """One call that is offered to each candidate model until one answers.

    With ``json_mode`` a stream is collected completely before returning. Nothing has been
    sent to the client yet, so even a failure halfway can still fall back.
    """

    def __init__(
        self,
        ctx: CallContext,
        request: dict[str, Any],
        hold: TeamHold,
        *,
        stream: bool,
        json_mode: bool = False,
    ) -> None:
        """Take ownership of ``hold``: it is always charged or released by this call."""
        self.ctx = ctx
        self.request = request
        self.hold = hold
        self.stream = stream
        self.json_mode = json_mode
        self.failures: list[str] = []
        self.settled = False
        self.paid_reservation: Reservation | None = None

    async def run(self) -> CollectedCallResult | LiveStream:
        """Return the first answer, trying the candidates in order.

        Returns:
            A ``LiveStream`` for a normal stream, otherwise a finished result.

        Raises:
            APIError: 400 if a provider says the request is invalid, or 503
                ``all_providers_failed`` listing why each candidate failed.
        """
        try:
            open_breakers: list[tuple[int, ModelConfig]] = []
            for index, model in enumerate(self.ctx.candidates):
                if self.ctx.remaining_s() <= 0:
                    self._record_attempt(model, "deadline_exceeded", 0)
                    self._note_failure(model, "request deadline exceeded")
                    break
                if self._skip(model):
                    continue
                decision = await self._check_breaker(model)
                if not decision.allowed:
                    open_breakers.append((decision.open_until_ms, model))
                    self._record_attempt(model, "breaker_open", 0)
                    self._note_failure(model, f"circuit breaker {decision.state}")
                    continue
                has_more = bool(open_breakers) or any(
                    self.ctx.is_usable(later) for later in self.ctx.candidates[index + 1 :]
                )
                answer = await self._try_model(model, decision, has_more=has_more)
                if answer is not None:
                    return answer

            # Nothing else worked, so risk the blocked model that is closest to recovery.
            if open_breakers and self.ctx.remaining_s() > 0:
                _, model = min(open_breakers, key=lambda item: item[0])
                decision = BreakerDecision(allowed=True, state="forced_probe")
                answer = await self._try_model(model, decision, max_attempts=1)
                if answer is not None:
                    return answer

            reasons = "; ".join(self.failures) or "no providers available"
            raise APIError(503, "all_providers_failed", f"All providers failed: {reasons}")
        finally:
            if self.ctx.recorder is not None:
                self.ctx.recorder.excluded_wait_s = self.ctx.excluded_wait_s
            if not self.settled:
                self._settle(actual_inr=0, actual_tok=0)

    def _record_attempt(self, model: ModelConfig, outcome: str, ms: int) -> int:
        """Append one attempt with a short fixed outcome word onto the request trace."""
        if self.ctx.recorder is None:
            return -1
        return self.ctx.recorder.add_attempt(
            provider=model.provider,
            model=model.id,
            outcome=outcome,
            ms=ms,
        )

    def _note_failure(self, model: ModelConfig, reason: str) -> None:
        """Remember why a model was not used, for the final error message."""
        self.failures.append(f"{model.provider}/{model.id}: {reason}")

    def _skip(self, model: ModelConfig) -> bool:
        """Return True if chaos fails this provider or it has no API key."""
        if self.ctx.chaos_provider is not None and model.provider == self.ctx.chaos_provider:
            self.ctx.spawn(self.ctx.record_failure(model, is_chaos=True))
            self._record_attempt(model, "chaos", 0)
            self._note_failure(model, "chaos fail-provider")
            return True
        if model.provider not in self.ctx.adapters:
            self._note_failure(model, "provider not configured")
            return True
        return False

    async def _check_breaker(self, model: ModelConfig) -> BreakerDecision:
        """Ask whether the model may be called. Without Redis, every model may."""
        if not self.ctx.redis_ok:
            return BreakerDecision(allowed=True, state="bypassed")
        decision = await self.ctx.breaker.check(model.provider, model.id, is_chaos=False)
        if decision.redis_failed:
            self.ctx.redis_state["ok"] = False
        return decision

    async def _reserve_paid(self, model: ModelConfig) -> bool:
        """Reserve the platform's daily cap if this provider costs real money.

        Returns False if the model must be skipped. Without Redis the cap cannot be
        checked, so paid providers are skipped rather than risking real spending.
        """
        if model.provider not in PAID_PROVIDERS:
            return True
        if self.ctx.redis_ok:
            self.paid_reservation = await self.ctx.budget.reserve_platform_cap(
                reserve_inr=calculate_cost_micro_inr(
                    self.hold.input_tokens, self.hold.output_cap, model, self.ctx.usd_inr
                ),
                redis_state=self.ctx.redis_state,
            )
        if self.paid_reservation is not None:
            return True
        self._record_attempt(model, "cap_reached", 0)
        self._note_failure(
            model,
            "platform daily cap reached"
            if self.ctx.redis_ok
            else "paid provider skipped (Redis unavailable)",
        )
        return False

    async def _try_model(
        self,
        model: ModelConfig,
        decision: BreakerDecision,
        *,
        max_attempts: int = MAX_ATTEMPTS_PER_MODEL,
        has_more: bool = False,
    ) -> CollectedCallResult | LiveStream | None:
        """Call one model, retrying a temporary failure. Return None to try the next one."""
        if not await self._reserve_paid(model):
            self.ctx.spawn(self.ctx.release_probe(model, decision))
            return None
        try:
            for attempt in range(max_attempts):
                if self.ctx.remaining_s() <= 0:
                    await self.ctx.release_probe(model, decision)
                    self._record_attempt(model, "deadline_exceeded", 0)
                    self._note_failure(model, "request deadline exceeded")
                    return None
                attempt_started = time.perf_counter()
                try:
                    if self.stream:
                        return await self._attempt_stream(
                            model, decision, attempt_started=attempt_started
                        )
                    return await self._attempt_plain(
                        model,
                        decision,
                        has_more=has_more,
                        attempt_started=attempt_started,
                    )
                except ProviderError as exc:
                    error = exc

                attempt_ms = int((time.perf_counter() - attempt_started) * 1000)
                self._record_attempt(model, map_error_kind_to_outcome(error.kind), attempt_ms)
                if error.kind == "invalid_json_output" and self.json_mode:
                    return self._bad_json_result(model, decision, error)
                if error.kind == "bad_request":
                    # Another provider would reject it too, and the provider is healthy.
                    self.ctx.spawn(self.ctx.release_probe(model, decision))
                    raise provider_error_to_api_error(error)
                if should_count_error(error):
                    await self.ctx.record_failure(
                        model, decision, retry_after_s=error.retry_after
                    )
                if attempt + 1 == max_attempts or not _should_retry(error, decision):
                    self._note_failure(model, f"{error.kind} ({error.message})")
                    return None
                await self._wait_before_retry(error, attempt)
            return None
        finally:
            if self.paid_reservation is not None:
                self.ctx.spawn(
                    self.ctx.budget.settle(self.paid_reservation, actual_inr=0, actual_tok=0)
                )
                self.paid_reservation = None

    async def _wait_before_retry(self, error: ProviderError, attempt: int) -> None:
        """Sleep before a retry, but never past the request's deadline."""
        delay = min(
            _backoff_seconds(error, attempt, self.ctx.rng_fn), max(0.0, self.ctx.remaining_s())
        )
        if delay > 0:
            started = time.perf_counter()
            await self.ctx.sleep_fn(delay)
            self.ctx.excluded_wait_s += time.perf_counter() - started

    async def _attempt_plain(
        self,
        model: ModelConfig,
        decision: BreakerDecision,
        *,
        has_more: bool,
        attempt_started: float,
    ) -> CollectedCallResult:
        """Make one plain call and charge for it.

        While other models remain, one attempt may use at most 45 seconds, so a hanging
        provider cannot use up the whole request.
        """
        timeout_s = self.ctx.remaining_s()
        if has_more:
            timeout_s = min(timeout_s, PLAIN_ATTEMPT_CAP_S)
        started = time.perf_counter()
        try:
            async with asyncio.timeout(timeout_s):
                result = await self.ctx.adapters[model.provider].complete(self.request, model)
        except asyncio.CancelledError:
            await self.ctx.release_probe(model, decision)
            raise
        except TimeoutError as exc:
            raise ProviderError(
                "timeout", provider=model.provider, message="plain attempt timed out"
            ) from exc
        finally:
            self.ctx.excluded_wait_s += time.perf_counter() - started

        text, tool_calls = extract_plain_output(result.payload)
        usage, estimated = resolve_usage(
            result.usage,
            request_dict=self.request,
            output_text=text,
            output_tool_calls=tool_calls,
        )
        self._record_attempt(
            model, "ok", int((time.perf_counter() - attempt_started) * 1000)
        )
        settlement = self.charge(model, usage, estimated=estimated)
        self.ctx.spawn(self.ctx.record_success(model, decision))
        return CollectedCallResult(
            provider=result.provider,
            model=result.model,
            fallback=model.id != self.ctx.first_choice_id,
            usage=usage,
            output_text=text,
            tool_calls=tool_calls,
            payload=result.payload,
            finish_reason=_extract_plain_finish_reason(result.payload),
            settlement=settlement,
        )

    async def _attempt_stream(
        self,
        model: ModelConfig,
        decision: BreakerDecision,
        *,
        attempt_started: float | None = None,
    ) -> CollectedCallResult | LiveStream:
        """Open a stream and wait for its first text, or for all of it in JSON mode."""
        stream_started = attempt_started if attempt_started is not None else time.perf_counter()
        upstream = self.ctx.adapters[model.provider].stream(self.request, model)
        meter = StreamMeter()
        chunks: list[StreamChunk] = []
        started = time.perf_counter()
        has_content = False
        try:
            while self.json_mode or not has_content:
                chunk = await self._next_chunk(upstream)
                chunks.append(chunk)
                meter.add(chunk)
                if not has_content and chunk_has_content(chunk):
                    has_content = True
                    ttft_ms = (time.perf_counter() - started) * 1000.0
                    self.ctx.spawn(self.ctx.record_first_token(model, ttft_ms))
        except StopAsyncIteration as exc:
            await upstream.aclose()
            if not self.json_mode:
                raise ProviderError(
                    "stream_error",
                    provider=model.provider,
                    message="stream closed before emitting content",
                ) from exc
            self._record_attempt(
                model, "ok", int((time.perf_counter() - stream_started) * 1000)
            )
            self.ctx.spawn(self.ctx.record_success(model, decision))
            return self._collected(model, meter, chunks)
        except TimeoutError as exc:
            await upstream.aclose()
            raise ProviderError(
                "timeout", provider=model.provider, message="request deadline exceeded"
            ) from exc
        except ProviderError:
            await upstream.aclose()
            raise
        except (ClientDisconnected, asyncio.CancelledError) as exc:
            # Charge before closing, because closing can itself be cancelled.
            self._record_attempt(
                model, "disconnected", int((time.perf_counter() - stream_started) * 1000)
            )
            result = self._collected(model, meter, chunks, disconnected=True)
            self.ctx.spawn(self.ctx.release_probe(model, decision))
            await upstream.aclose()
            if isinstance(exc, asyncio.CancelledError):
                raise
            return result
        except Exception:
            await upstream.aclose()
            await self.ctx.release_probe(model, decision)
            raise

        attempt_idx = self._record_attempt(
            model, "ok", int((time.perf_counter() - stream_started) * 1000)
        )
        live = LiveStream(
            self,
            model,
            decision,
            upstream,
            meter,
            chunks,
            self.paid_reservation,
            attempt_index=attempt_idx,
            attempt_started=stream_started,
        )
        self.settled = True  # The stream now owns both reservations.
        self.paid_reservation = None
        return live

    async def _next_chunk(self, upstream: AsyncIterator[StreamChunk]) -> StreamChunk:
        """Wait for the next chunk, checking regularly whether the client has left.

        Raises:
            TimeoutError: If the request's deadline passes.
            ClientDisconnected: If the client closes the connection.
            StopAsyncIteration: If the stream is complete.
        """
        if await self.ctx.raw_request.is_disconnected():
            raise ClientDisconnected
        started = time.perf_counter()
        task = asyncio.ensure_future(anext(upstream))
        try:
            while True:
                remaining = self.ctx.remaining_s()
                if remaining <= 0:
                    raise TimeoutError
                await asyncio.wait({task}, timeout=min(remaining, DISCONNECT_POLL_S))
                if task.done():
                    return task.result()
                if await self.ctx.raw_request.is_disconnected():
                    raise ClientDisconnected
        finally:
            self.ctx.excluded_wait_s += time.perf_counter() - started
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    def _collected(
        self,
        model: ModelConfig,
        meter: StreamMeter,
        chunks: list[StreamChunk],
        *,
        disconnected: bool = False,
    ) -> CollectedCallResult:
        """Charge for a collected stream and describe it.

        If the client left before the provider sent anything, nothing is charged.
        """
        if chunks:
            usage, estimated = meter.total_with_flag(self.request, truncated=disconnected)
        else:
            usage, estimated = Usage(0, 0, 0), False
        return CollectedCallResult(
            provider=model.provider,
            model=model.id,
            fallback=model.id != self.ctx.first_choice_id,
            usage=usage,
            output_text=_answer_text(chunks),
            tool_calls=meter.tool_calls,
            buffered_chunks=chunks,
            finish_reason=_extract_stream_finish_reason(chunks),
            disconnected=disconnected,
            settlement=self.charge(model, usage, estimated=estimated),
        )

    def _bad_json_result(
        self, model: ModelConfig, decision: BreakerDecision, error: ProviderError
    ) -> CollectedCallResult:
        """Return the provider's "the model wrote bad JSON" error as an answer to repair."""
        self.ctx.spawn(self.ctx.release_probe(model, decision))
        return CollectedCallResult(
            provider=model.provider,
            model=model.id,
            fallback=model.id != self.ctx.first_choice_id,
            usage=Usage(0, 0, 0),
            output_text="",
            tool_calls=[],
            invalid_json_error=error.message,
            failed_generation=error.failed_generation,
            settlement=self._settle(actual_inr=0, actual_tok=0),
        )

    def charge(
        self,
        model: ModelConfig,
        usage: Usage,
        *,
        estimated: bool = False,
    ) -> asyncio.Task[Any]:
        """Charge the team, and the daily cap for a paid provider, for real usage."""
        cost = calculate_cost_micro_inr(
            usage.prompt_tokens, usage.completion_tokens, model, self.ctx.usd_inr
        )
        if self.ctx.recorder is not None:
            self.ctx.recorder.add_charge(
                input_tokens=usage.prompt_tokens,
                output_tokens=usage.completion_tokens,
                cost_micro_inr=cost,
                usage_estimated=estimated,
            )
        return self._settle(actual_inr=cost, actual_tok=usage.total_tokens)

    def _settle(self, *, actual_inr: int, actual_tok: int) -> asyncio.Task[Any]:
        """Replace the reservations with the real cost, in the background.

        Returns the task that settles the team's budget.
        """
        self.settled = True
        budget = self.ctx.budget
        if self.paid_reservation is not None:
            self.ctx.spawn(
                budget.settle(self.paid_reservation, actual_inr=actual_inr, actual_tok=actual_tok)
            )
            self.paid_reservation = None
        return self.ctx.spawn(
            budget.settle(self.hold.reservation, actual_inr=actual_inr, actual_tok=actual_tok)
        )


class LiveStream:
    """A stream whose first text has arrived, ready to be sent to the client.

    It owns the provider connection and the reservations until the last event is sent.
    """

    def __init__(
        self,
        call: ProviderCall,
        model: ModelConfig,
        decision: BreakerDecision,
        upstream: AsyncIterator[StreamChunk],
        meter: StreamMeter,
        chunks: list[StreamChunk],
        paid_reservation: Reservation | None,
        *,
        attempt_index: int = -1,
        attempt_started: float | None = None,
    ) -> None:
        """Remember the open stream and the ``chunks`` that were read so far."""
        self.call = call
        self.ctx = call.ctx
        self.model = model
        self.decision = decision
        self.upstream = upstream
        self.meter = meter
        self.chunks = chunks
        self.paid_reservation = paid_reservation
        self.attempt_index = attempt_index
        self.attempt_started = attempt_started if attempt_started is not None else time.perf_counter()
        self.completed = False
        self.outcome_recorded = False

    @property
    def fallback(self) -> bool:
        """Return True if this is not the model that was tried first."""
        return self.model.id != self.ctx.first_choice_id

    async def events(
        self,
        *,
        include_usage: bool,
        on_complete: Callable[
            [str, str, str, Usage, str | None, list[dict[str, Any]]],
            Coroutine[Any, Any, Any],
        ]
        | None = None,
    ) -> AsyncIterator[str]:
        """Yield server-sent events: the chunks already read, then new ones as they arrive.

        A failure is sent as an error event without ``[DONE]``, because HTTP 200 has
        already been sent. However the stream ends, the team is charged for what was
        received and the provider connection is closed. If ``on_complete`` is provided,
        it is scheduled in the background only after a clean completion.
        """
        visible_parts: list[str] = []
        finish_reason: str | None = None
        stream_status = 499
        stream_error_code: str | None = "client_disconnected"
        attempt_outcome = "disconnected"

        def _collect_visible(chunk: StreamChunk) -> None:
            nonlocal finish_reason
            for choice in chunk.data.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                if choice.get("finish_reason") is not None:
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta")
                if isinstance(delta, dict) and isinstance(delta.get("content"), str):
                    visible_parts.append(delta["content"])

        try:
            for chunk in self.chunks:
                _collect_visible(chunk)
                if include_usage or not chunk.is_usage_only:
                    if self.ctx.recorder is not None and chunk_has_content(chunk):
                        self.ctx.recorder.mark_first_stream_byte()
                    yield _sse(chunk.data)
            while not await self.ctx.raw_request.is_disconnected():
                wait_started = time.perf_counter()
                try:
                    async with asyncio.timeout(max(0.0, self.ctx.remaining_s())):
                        chunk = await anext(self.upstream)
                except StopAsyncIteration:
                    self.ctx.excluded_wait_s += time.perf_counter() - wait_started
                    self.completed = True
                    stream_status = 200
                    stream_error_code = None
                    attempt_outcome = "ok"
                    self._record(self.ctx.record_success(self.model, self.decision))
                    yield "data: [DONE]\n\n"
                    if on_complete is not None:
                        final_usage = self.meter.total(self.call.request, truncated=False)
                        self.ctx.spawn(
                            on_complete(
                                "".join(visible_parts),
                                self.model.provider,
                                self.model.id,
                                final_usage,
                                finish_reason,
                                self.meter.tool_calls,
                            )
                        )
                    return
                except TimeoutError:
                    self.ctx.excluded_wait_s += time.perf_counter() - wait_started
                    stream_status = 502
                    stream_error_code = "stream_failed"
                    attempt_outcome = "timeout"
                    self._record(self.ctx.record_failure(self.model, self.decision))
                    yield _sse_error(f"Provider {self.model.provider} timed out mid-stream.")
                    return
                except ProviderError as exc:
                    self.ctx.excluded_wait_s += time.perf_counter() - wait_started
                    stream_status = 502
                    stream_error_code = "stream_failed"
                    attempt_outcome = map_error_kind_to_outcome(exc.kind)
                    if should_count_error(exc):
                        self._record(
                            self.ctx.record_failure(
                                self.model, self.decision, retry_after_s=exc.retry_after
                            )
                        )
                    yield _sse_error(f"Provider {exc.provider} failed mid-stream: {exc.message}")
                    return
                self.ctx.excluded_wait_s += time.perf_counter() - wait_started
                self.meter.add(chunk)
                _collect_visible(chunk)
                if include_usage or not chunk.is_usage_only:
                    if self.ctx.recorder is not None and chunk_has_content(chunk):
                        self.ctx.recorder.mark_first_stream_byte()
                    yield _sse(chunk.data)
        finally:
            # Charge before closing and before finishing the trace so partial tokens/cost match.
            self.call.paid_reservation = self.paid_reservation
            usage, estimated = self.meter.total_with_flag(
                self.call.request, truncated=not self.completed
            )
            self.call.charge(self.model, usage, estimated=estimated)
            if self.ctx.recorder is not None:
                total_ms = int((time.perf_counter() - self.attempt_started) * 1000)
                self.ctx.recorder.update_attempt(
                    self.attempt_index, outcome=attempt_outcome, ms=total_ms
                )
                self.ctx.recorder.set_winner(
                    provider=self.model.provider,
                    model=self.model.id,
                    fallback=self.fallback,
                )
                resp_text = "".join(visible_parts)
                if not resp_text and self.meter.tool_calls:
                    resp_text = json.dumps(self.meter.tool_calls, ensure_ascii=False)
                self.ctx.recorder.finish(
                    status=stream_status,
                    error_code=stream_error_code,
                    response_text=resp_text or None,
                )
            if not self.outcome_recorded:
                self.ctx.spawn(self.ctx.release_probe(self.model, self.decision))
            await self.upstream.aclose()

    def _record(self, outcome: Coroutine[Any, Any, None]) -> None:
        """Save the result for the circuit breaker without delaying the stream."""
        self.outcome_recorded = True
        self.ctx.spawn(outcome)


def _sse(data: dict[str, Any]) -> str:
    """Format one server-sent event."""
    return f"data: {json.dumps(data)}\n\n"


def _sse_error(message: str) -> str:
    """Format a failure that happened after the stream had started."""
    return _sse(
        error_payload(message=message, code="all_providers_failed", error_type="server_error")
    )
