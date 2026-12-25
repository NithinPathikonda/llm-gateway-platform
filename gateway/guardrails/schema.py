"""JSON schema validation, single-retry repair, and buffered SSE replay.

Called by ``gateway/pipeline.py`` in two places:
1. Before PII redaction and provider calls: ``validate_client_response_format()`` rejects
   invalid client schemas or unresolvable/remote ``$ref`` URLs with HTTP 400.
2. Around provider calls when ``response_format`` is ``json_schema`` or ``json_object``:
   validates the answer (stripping code fences), runs at most one budgeted repair call on
   failure, and replays buffered streaming answers as OpenAI SSE chunks + ``[DONE]``.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from dataclasses import dataclass, replace
from typing import Any

import jsonschema
import jsonschema.validators
from fastapi import Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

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
from gateway.usage import (
    calculate_cost_micro_inr,
    extract_plain_output,
    reserve_input_tokens_upper_bound,
    resolve_output_cap,
    resolve_usage,
)
from shared.models import ModelConfig
from shared.schemas import APIError

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:[a-zA-Z0-9_+-]+)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL,
)

# Schema container keywords whose immediate keys are user-defined names, not schema keywords.
_SUBSCHEMA_MAP_KEYS: frozenset[str] = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"}
)

MAX_REPAIR_PREVIEW_CHARS = 4000
MAX_ERROR_REASON_CHARS = 240


@dataclass(frozen=True)
class SchemaSpec:
    """Validated client ``response_format`` requirement created by ``validate_client_response_format()``.

    Attributes:
        mode: ``"json_schema"`` or ``"json_object"``.
        schema: The client's JSON Schema dict, or None in ``"json_object"`` mode.
        validator: Compiled ``jsonschema`` validator bound to an empty registry, or None.
    """

    mode: str  # "json_schema" or "json_object"
    schema: dict[str, Any] | None = None
    validator: Any = None


@dataclass(frozen=True)
class ValidationOutcome:
    """Result of validating a model's text output against a ``SchemaSpec``.

    Attributes:
        valid: True if the output parsed as JSON and satisfied the schema.
        cleaned_text: Output with surrounding markdown code fences removed when present.
        fences_stripped: True if code fences were removed so callers return clean JSON.
        error_reason: Short validation error message when ``valid`` is False, else None.
    """

    valid: bool
    cleaned_text: str
    fences_stripped: bool
    error_reason: str | None = None


def _collect_refs(node: Any, refs: list[str], *, in_name_map: bool = False) -> None:
    """Collect all schema ``$ref`` strings without misreading property names called ``$ref``."""
    if isinstance(node, dict):
        if in_name_map:
            for subschema in node.values():
                _collect_refs(subschema, refs, in_name_map=False)
            return
        for key, value in node.items():
            if key == "$ref" and isinstance(value, str):
                refs.append(value)
            elif key in _SUBSCHEMA_MAP_KEYS and isinstance(value, dict):
                _collect_refs(value, refs, in_name_map=True)
            elif isinstance(value, (dict, list)):
                _collect_refs(value, refs, in_name_map=False)
    elif isinstance(node, list):
        for item in node:
            _collect_refs(item, refs, in_name_map=False)


def _check_refs_resolvable(schema: dict[str, Any]) -> None:
    """Verify every ``$ref`` resolves locally against an empty registry (no remote fetches)."""
    refs: list[str] = []
    _collect_refs(schema, refs)
    if not refs:
        return

    base_uri = "urn:tomato:client-schema"
    try:
        resource = Resource.from_contents(schema, default_specification=DRAFT202012)
        registry = Registry().with_resource(base_uri, resource)
        resolver = registry.resolver(base_uri)
    except Exception as exc:  # noqa: BLE001
        raise APIError(
            400,
            "invalid_request",
            f"Invalid JSON schema: {exc}",
            param="response_format",
        ) from exc

    for ref in refs:
        try:
            resolver.lookup(ref)
        except (Unresolvable, Exception) as exc:  # noqa: BLE001
            raise APIError(
                400,
                "invalid_request",
                f"Unresolvable $ref in JSON schema: {ref}",
                param="response_format",
            ) from exc


def validate_client_response_format(
    response_format: dict[str, Any] | None,
) -> SchemaSpec | None:
    """Validate ``response_format`` before any provider call.

    Returns ``None`` when no JSON validation is requested (``None`` or ``type: "text"``).
    Raises ``APIError(400, "invalid_request")`` if the client's schema is invalid or
    contains an unresolvable/remote ``$ref``.
    """
    if response_format is None:
        return None
    if not isinstance(response_format, dict):
        raise APIError(
            400,
            "invalid_request",
            "response_format must be an object.",
            param="response_format",
        )

    rf_type = response_format.get("type")
    if rf_type in (None, "text"):
        return None
    if rf_type == "json_object":
        return SchemaSpec(mode="json_object")
    if rf_type != "json_schema":
        raise APIError(
            400,
            "invalid_request",
            f"Unsupported response_format type: {rf_type!r}.",
            param="response_format",
        )

    json_schema_obj = response_format.get("json_schema")
    if not isinstance(json_schema_obj, dict):
        raise APIError(
            400,
            "invalid_request",
            "response_format.json_schema must be an object.",
            param="response_format",
        )

    schema = json_schema_obj.get("schema")
    if not isinstance(schema, dict):
        raise APIError(
            400,
            "invalid_request",
            "response_format.json_schema.schema must be an object.",
            param="response_format",
        )

    try:
        validator_cls = jsonschema.validators.validator_for(schema)
        validator_cls.check_schema(schema)
    except jsonschema.SchemaError as exc:
        reason = _shorten(exc.message)
        raise APIError(
            400,
            "invalid_request",
            f"Invalid JSON schema: {reason}",
            param="response_format",
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise APIError(
            400,
            "invalid_request",
            f"Invalid JSON schema: {_shorten(str(exc))}",
            param="response_format",
        ) from exc

    _check_refs_resolvable(schema)

    # Empty Registry() guarantees jsonschema never performs network fetches for $ref.
    validator = validator_cls(schema, registry=Registry())
    return SchemaSpec(mode="json_schema", schema=schema, validator=validator)


def strip_code_fences(text: str) -> tuple[str, bool]:
    """Remove surrounding markdown code fences (e.g. ```json ... ```) if present."""
    match = _CODE_FENCE_RE.match(text)
    if match:
        return match.group(1).strip(), True
    return text, False


def _shorten(text: str, limit: int = MAX_ERROR_REASON_CHARS) -> str:
    """Collapse whitespace in ``text`` and truncate it to ``limit`` characters."""
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3] + "..."


def _reject_constant(name: str) -> Any:
    """Refuse NaN and Infinity, which Python accepts but JSON does not allow."""
    raise ValueError(f"{name} is not valid JSON")


def validate_output(text: str, spec: SchemaSpec) -> ValidationOutcome:
    """Strip code fences, parse JSON, and validate against ``spec``."""
    cleaned, stripped = strip_code_fences(text)
    try:
        parsed = json.loads(cleaned, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        return ValidationOutcome(
            valid=False,
            cleaned_text=cleaned,
            fences_stripped=stripped,
            error_reason=_shorten(f"Invalid JSON: {exc}"),
        )

    if spec.mode == "json_object":
        if not isinstance(parsed, dict):
            return ValidationOutcome(
                valid=False,
                cleaned_text=cleaned,
                fences_stripped=stripped,
                error_reason=f"Expected a JSON object, got {type(parsed).__name__}.",
            )
        return ValidationOutcome(
            valid=True,
            cleaned_text=cleaned,
            fences_stripped=stripped,
        )

    try:
        spec.validator.validate(parsed)
    except jsonschema.ValidationError as exc:
        path = ".".join(str(p) for p in exc.absolute_path)
        prefix = f"at '{path}': " if path else ""
        return ValidationOutcome(
            valid=False,
            cleaned_text=cleaned,
            fences_stripped=stripped,
            error_reason=_shorten(f"{prefix}{exc.message}"),
        )
    except (Unresolvable, Exception) as exc:  # noqa: BLE001
        return ValidationOutcome(
            valid=False,
            cleaned_text=cleaned,
            fences_stripped=stripped,
            error_reason=_shorten(f"Schema validation error: {exc}"),
        )

    return ValidationOutcome(
        valid=True,
        cleaned_text=cleaned,
        fences_stripped=stripped,
    )


def build_repair_request(
    redacted_request: dict[str, Any],
    *,
    previous_answer: str,
    validation_error: str,
) -> dict[str, Any]:
    """Build a single repair request from the already-redacted original request.

    Ends with a ``user`` message (never assistant prefill, which Anthropic rejects).
    """
    repair_req = copy.deepcopy(redacted_request)
    messages = list(repair_req.get("messages") or [])

    preview = previous_answer.strip()
    if len(preview) > MAX_REPAIR_PREVIEW_CHARS:
        preview = preview[:MAX_REPAIR_PREVIEW_CHARS] + "..."

    if preview:
        messages.append({"role": "assistant", "content": preview})

    messages.append(
        {
            "role": "user",
            "content": (
                "Your previous response did not match the required JSON format.\n"
                f"Validation error: {_shorten(validation_error)}\n"
                "Please reply with ONLY the corrected valid JSON matching the required schema, "
                "with no markdown code fences or extra text."
            ),
        }
    )
    repair_req["messages"] = messages
    return repair_req


def combine_usage(first: Usage, second: Usage) -> Usage:
    """Sum token counts from the initial call and the repair call."""
    prompt = first.prompt_tokens + second.prompt_tokens
    completion = first.completion_tokens + second.completion_tokens
    return Usage(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
    )


async def replay_json_as_sse(
    *,
    content: str,
    model_id: str,
    usage: Usage,
    include_usage: bool,
    completion_id: str | None = None,
) -> AsyncIterator[str]:
    """Replay a validated JSON answer as standard OpenAI SSE chunks + ``[DONE]``."""
    cid = completion_id or f"chatcmpl-schema-{int(time.time() * 1000)}"
    created = int(time.time())

    content_chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": content},
                "finish_reason": None,
            }
        ],
    }
    yield f"data: {json.dumps(content_chunk)}\n\n"

    finish_chunk = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }
    yield f"data: {json.dumps(finish_chunk)}\n\n"

    if include_usage:
        usage_chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_id,
            "choices": [],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
        }
        yield f"data: {json.dumps(usage_chunk)}\n\n"

    yield "data: [DONE]\n\n"


@dataclass
class CollectedCallResult:
    """Normalized result of one routed provider call (plain or buffered stream).

    Created by ``execute_schema_call()`` and consumed by ``run_schema_completion()``.
    ``invalid_json_error`` is set when Groq rejects model output with ``json_validate_failed``;
    ``disconnected`` is True when the client closed the connection while buffering a stream.
    """

    provider: str
    model: str
    fallback: bool
    usage: Usage
    output_text: str
    tool_calls: list[dict[str, Any]]
    payload: dict[str, Any] | None = None
    buffered_chunks: list[StreamChunk] | None = None
    invalid_json_error: str | None = None
    failed_generation: str | None = None
    disconnected: bool = False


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


def _validate_call(result: CollectedCallResult, spec: SchemaSpec) -> ValidationOutcome:
    """Validate one call's answer, and say so when it failed because it was cut off.

    Reasoning models can use all of ``max_tokens`` before writing any answer. A plain
    "invalid JSON" message would hide that from the client.
    """
    outcome = validate_output(result.output_text, spec)
    if outcome.valid:
        return outcome
    if result.payload is not None:
        choice_lists = [result.payload.get("choices")]
    else:
        choice_lists = [chunk.data.get("choices") for chunk in result.buffered_chunks or []]
    cut_off = any(
        isinstance(choice, dict) and choice.get("finish_reason") == "length"
        for choices in choice_lists
        for choice in choices or []
    )
    if not cut_off:
        return outcome
    return replace(
        outcome,
        error_reason="The answer was cut off by max_tokens. Use a higher max_tokens value.",
    )


async def replay_buffered_chunks_as_sse(
    chunks: list[StreamChunk],
    *,
    include_usage: bool,
) -> AsyncIterator[str]:
    """Replay buffered stream chunks (e.g. tool calls in a schema stream) + ``[DONE]``."""
    for chunk in chunks:
        if chunk.is_usage_only and not include_usage:
            continue
        yield f"data: {json.dumps(chunk.data)}\n\n"
    yield "data: [DONE]\n\n"


def apply_plain_schema_result(
    payload: dict[str, Any],
    *,
    cleaned_text: str,
    fences_stripped: bool,
    total_usage: Usage,
    repaired: bool,
) -> dict[str, Any]:
    """Update a plain completion payload with clean JSON text and combined usage."""
    out = copy.deepcopy(payload)
    if fences_stripped:
        choices = out.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            msg = choices[0].get("message")
            if isinstance(msg, dict):
                msg["content"] = cleaned_text
    if repaired:
        out["usage"] = {
            "prompt_tokens": total_usage.prompt_tokens,
            "completion_tokens": total_usage.completion_tokens,
            "total_tokens": total_usage.total_tokens,
        }
    return out


async def run_schema_completion(
    *,
    schema_spec: SchemaSpec,
    redacted_request: dict[str, Any],
    stream: bool,
    include_usage: bool,
    first_reservation: Any,
    execute_call: Callable[[dict[str, Any], Any], Awaitable[CollectedCallResult]],
    reserve_for_repair: Callable[[dict[str, Any]], Awaitable[Any]],
    build_headers: Callable[[str, str, bool], dict[str, str]],
) -> Response:
    """Run initial call, validate JSON output, and perform at most one repair call.

    - Skips validation when the model returned tool calls.
    - Treats Groq's ``json_validate_failed`` as an invalid answer, not a bad client request.
    - Charges both calls (first call is settled inside ``execute_call`` before reserving
      the repair call).
    - Returns combined usage and headers from whichever call produced the final answer.
    """
    first = await execute_call(redacted_request, first_reservation)
    if first.disconnected:
        return Response(status_code=499)

    if first.tool_calls:
        headers = build_headers(first.provider, first.model, first.fallback)
        if not stream:
            return JSONResponse(status_code=200, content=first.payload, headers=headers)
        return StreamingResponse(
            replay_buffered_chunks_as_sse(
                first.buffered_chunks or [],
                include_usage=include_usage,
            ),
            status_code=200,
            media_type="text/event-stream",
            headers=headers,
        )

    if first.invalid_json_error is not None:
        first_valid = False
        first_error = first.invalid_json_error
        prev_answer = first.failed_generation or ""
        first_cleaned = ""
        first_stripped = False
    else:
        outcome = _validate_call(first, schema_spec)
        first_valid = outcome.valid
        first_error = outcome.error_reason or "Output did not match schema."
        prev_answer = first.output_text
        first_cleaned = outcome.cleaned_text
        first_stripped = outcome.fences_stripped

    if first_valid:
        headers = build_headers(first.provider, first.model, first.fallback)
        if not stream:
            payload = apply_plain_schema_result(
                first.payload or {},
                cleaned_text=first_cleaned,
                fences_stripped=first_stripped,
                total_usage=first.usage,
                repaired=False,
            )
            return JSONResponse(status_code=200, content=payload, headers=headers)
        return StreamingResponse(
            replay_json_as_sse(
                content=first_cleaned,
                model_id=first.model,
                usage=first.usage,
                include_usage=include_usage,
            ),
            status_code=200,
            media_type="text/event-stream",
            headers=headers,
        )

    # Invalid on the first attempt -> reserve fresh budget and make exactly ONE repair call.
    repair_req = build_repair_request(
        redacted_request,
        previous_answer=prev_answer,
        validation_error=first_error,
    )
    repair_reservation = await reserve_for_repair(repair_req)
    second = await execute_call(repair_req, repair_reservation)
    if second.disconnected:
        return Response(status_code=499)

    total_usage = combine_usage(first.usage, second.usage)
    headers = build_headers(second.provider, second.model, second.fallback)

    if second.tool_calls:
        if not stream:
            payload = apply_plain_schema_result(
                second.payload or {},
                cleaned_text="",
                fences_stripped=False,
                total_usage=total_usage,
                repaired=True,
            )
            return JSONResponse(status_code=200, content=payload, headers=headers)
        return StreamingResponse(
            replay_buffered_chunks_as_sse(
                second.buffered_chunks or [],
                include_usage=include_usage,
            ),
            status_code=200,
            media_type="text/event-stream",
            headers=headers,
        )

    if second.invalid_json_error is not None:
        raise APIError(
            422,
            "schema_validation_failed",
            f"Model output failed JSON schema validation after repair: {_shorten(second.invalid_json_error)}",
        )

    second_outcome = _validate_call(second, schema_spec)
    if not second_outcome.valid:
        reason = second_outcome.error_reason or "Output did not match schema."
        raise APIError(
            422,
            "schema_validation_failed",
            f"Model output failed JSON schema validation after repair: {reason}",
        )

    if not stream:
        payload = apply_plain_schema_result(
            second.payload or {},
            cleaned_text=second_outcome.cleaned_text,
            fences_stripped=second_outcome.fences_stripped,
            total_usage=total_usage,
            repaired=True,
        )
        return JSONResponse(status_code=200, content=payload, headers=headers)

    return StreamingResponse(
        replay_json_as_sse(
            content=second_outcome.cleaned_text,
            model_id=second.model,
            usage=total_usage,
            include_usage=include_usage,
        ),
        status_code=200,
        media_type="text/event-stream",
        headers=headers,
    )


@dataclass
class SchemaExecutionContext:
    """Dependencies passed from pipeline.py to run schema-validated routed calls."""

    raw_request: Request
    stream: bool
    candidates: list[ModelConfig]
    adapters: dict[str, ProviderAdapter]
    first_choice_id: str
    deadline: float
    chaos_provider: str | None
    team_id: int
    usd_inr: int
    redis_client: Any
    redis_state: dict[str, bool]
    breaker: CircuitBreaker
    budget: BudgetManager
    spawn_bg: Callable[[Coroutine[Any, Any, Any]], None]
    reserve_paid: Callable[..., Awaitable[tuple[bool, Reservation | None]]]
    accumulate_chunk: Callable[[StreamChunk, list[str], dict[int, dict[str, str]]], Usage | None]
    should_retry: Callable[[ProviderError, int, BreakerDecision], bool]
    backoff_seconds: Callable[[ProviderError, int, Callable[[], float]], float]
    to_api_error: Callable[[ProviderError], APIError]
    add_wait_s: Callable[[float], None]
    sleep_fn: Callable[[float], Awaitable[Any]]
    rng_fn: Callable[[], float]
    max_attempts_per_model: int = 2
    plain_attempt_cap_s: float = 45.0


async def execute_schema_call(
    ctx: SchemaExecutionContext,
    call_req: dict[str, Any],
    call_reservation: Reservation,
) -> CollectedCallResult:
    """Run one routed provider call for schema mode (plain or buffered stream).

    Handles retries, circuit breaker, chaos, paid-provider daily cap, Groq's
    ``json_validate_failed`` (treated as invalid model output), and client disconnect
    while collecting a schema stream (settling budget and closing the provider stream).
    """
    call_out_cap, _ = resolve_output_cap(call_req)
    call_in_tok = reserve_input_tokens_upper_bound(call_req)
    call_reasons: list[str] = []
    call_open_breakers: list[tuple[int, ModelConfig]] = []
    call_settled = False

    async def safe_record_success(cand: ModelConfig, dec: BreakerDecision) -> None:
        """Record a provider success in the circuit breaker if Redis is still healthy."""
        if not ctx.redis_state.get("ok", True):
            return
        state, _ = await ctx.breaker.record_success(cand.provider, cand.id, decision=dec)
        if state == "bypassed" and ctx.redis_client is not None and hasattr(ctx.redis_client, "register_script"):
            ctx.redis_state["ok"] = False

    async def safe_record_failure(
        cand: ModelConfig,
        dec: BreakerDecision | None = None,
        *,
        retry_after_s: float | None = None,
        team_id: int | None = None,
        is_chaos: bool = False,
    ) -> None:
        """Record a real or chaos provider failure in the circuit breaker if Redis is healthy."""
        if not ctx.redis_state.get("ok", True):
            return
        state, _ = await ctx.breaker.record_failure(
            cand.provider,
            cand.id,
            decision=dec,
            retry_after_s=retry_after_s,
            team_id=team_id,
            is_chaos=is_chaos,
        )
        if state == "bypassed" and ctx.redis_client is not None and hasattr(ctx.redis_client, "register_script"):
            ctx.redis_state["ok"] = False

    async def safe_record_ttft(cand: ModelConfig, ttft_ms: float) -> None:
        """Update the exponential moving average time-to-first-token (ms) in Redis."""
        if not ctx.redis_state.get("ok", True):
            return
        ok = await record_ttft(ctx.redis_client, cand.provider, cand.id, ttft_ms)
        if not ok:
            ctx.redis_state["ok"] = False

    async def try_candidate(
        candidate: ModelConfig,
        decision: BreakerDecision,
        *,
        platform_res: Reservation | None,
        allow_retry: bool,
        has_more_candidates: bool,
    ) -> CollectedCallResult | None:
        """Attempt one candidate model (plain or buffered stream) with retries and settlement."""
        nonlocal call_settled
        adapter = ctx.adapters[candidate.provider]
        max_attempts = ctx.max_attempts_per_model if allow_retry else 1
        platform_settled = False

        try:
            for attempt in range(max_attempts):
                remaining = ctx.deadline - time.monotonic()
                if remaining <= 0:
                    await ctx.breaker.release_probe(
                        candidate.provider, candidate.id, decision=decision
                    )
                    call_reasons.append(
                        f"{candidate.provider}/{candidate.id}: request deadline exceeded"
                    )
                    return None

                exc: ProviderError | None = None
                if not ctx.stream:
                    attempt_timeout = (
                        min(remaining, ctx.plain_attempt_cap_s)
                        if has_more_candidates
                        else remaining
                    )
                    wait_start = time.perf_counter()
                    try:
                        async with asyncio.timeout(attempt_timeout):
                            result = await adapter.complete(call_req, candidate)
                    except asyncio.CancelledError:
                        await ctx.breaker.release_probe(
                            candidate.provider, candidate.id, decision=decision
                        )
                        raise
                    except TimeoutError:
                        ctx.add_wait_s(time.perf_counter() - wait_start)
                        exc = ProviderError(
                            "timeout",
                            provider=candidate.provider,
                            message="plain attempt timed out",
                        )
                    except ProviderError as err:
                        ctx.add_wait_s(time.perf_counter() - wait_start)
                        exc = err
                    else:
                        ctx.add_wait_s(time.perf_counter() - wait_start)
                        out_text, out_tcs = extract_plain_output(result.payload)
                        final_usage, _ = resolve_usage(
                            result.usage,
                            request_dict=call_req,
                            output_text=out_text,
                            output_tool_calls=out_tcs,
                            truncated=False,
                        )
                        actual_inr = calculate_cost_micro_inr(
                            final_usage.prompt_tokens,
                            final_usage.completion_tokens,
                            candidate,
                            ctx.usd_inr,
                        )
                        call_settled = True
                        await ctx.budget.settle(
                            call_reservation,
                            actual_inr=actual_inr,
                            actual_tok=final_usage.total_tokens,
                        )
                        if platform_res is not None:
                            platform_settled = True
                            await ctx.budget.settle(
                                platform_res,
                                actual_inr=actual_inr,
                                actual_tok=final_usage.total_tokens,
                            )
                        if ctx.redis_state.get("ok", True):
                            ctx.spawn_bg(safe_record_success(candidate, decision))
                        return CollectedCallResult(
                            provider=result.provider,
                            model=result.model,
                            fallback=(candidate.id != ctx.first_choice_id),
                            usage=final_usage,
                            output_text=out_text,
                            tool_calls=out_tcs,
                            payload=result.payload,
                        )
                else:
                    upstream = adapter.stream(call_req, candidate)
                    buffered: list[StreamChunk] = []
                    text_parts: list[str] = []
                    tool_calls_by_idx: dict[int, dict[str, str]] = {}
                    last_usage: Usage | None = None
                    ttft_start = time.perf_counter()
                    got_first = False
                    disconnected = False

                    try:
                        while True:
                            if await ctx.raw_request.is_disconnected():
                                disconnected = True
                                break
                            step_rem = ctx.deadline - time.monotonic()
                            if step_rem <= 0:
                                raise TimeoutError
                            wait_start = time.perf_counter()
                            try:
                                async with asyncio.timeout(step_rem):
                                    chunk = await anext(upstream)
                            finally:
                                ctx.add_wait_s(time.perf_counter() - wait_start)
                            buffered.append(chunk)
                            u = ctx.accumulate_chunk(chunk, text_parts, tool_calls_by_idx)
                            if u is not None:
                                last_usage = u
                            if not got_first and chunk_has_content(chunk):
                                got_first = True
                                ttft_ms = (time.perf_counter() - ttft_start) * 1000.0
                                if ctx.redis_state.get("ok", True):
                                    ctx.spawn_bg(safe_record_ttft(candidate, ttft_ms))
                    except asyncio.CancelledError:
                        out_tcs = [
                            {"function": tc} for _, tc in sorted(tool_calls_by_idx.items())
                        ]
                        final_usage, _ = resolve_usage(
                            last_usage,
                            request_dict=call_req,
                            output_text="".join(text_parts),
                            output_tool_calls=out_tcs,
                            truncated=True,
                        )
                        actual_inr = calculate_cost_micro_inr(
                            final_usage.prompt_tokens,
                            final_usage.completion_tokens,
                            candidate,
                            ctx.usd_inr,
                        )
                        call_settled = True
                        ctx.spawn_bg(
                            ctx.budget.settle(
                                call_reservation,
                                actual_inr=actual_inr,
                                actual_tok=final_usage.total_tokens,
                            )
                        )
                        if platform_res is not None:
                            platform_settled = True
                            ctx.spawn_bg(
                                ctx.budget.settle(
                                    platform_res,
                                    actual_inr=actual_inr,
                                    actual_tok=final_usage.total_tokens,
                                )
                            )
                        if ctx.redis_state.get("ok", True):
                            ctx.spawn_bg(
                                ctx.breaker.release_probe(
                                    candidate.provider, candidate.id, decision=decision
                                )
                            )
                        await upstream.aclose()
                        raise
                    except StopAsyncIteration:
                        await upstream.aclose()
                        out_tcs = [
                            {"function": tc} for _, tc in sorted(tool_calls_by_idx.items())
                        ]
                        final_usage, _ = resolve_usage(
                            last_usage,
                            request_dict=call_req,
                            output_text="".join(text_parts),
                            output_tool_calls=out_tcs,
                            truncated=False,
                        )
                        actual_inr = calculate_cost_micro_inr(
                            final_usage.prompt_tokens,
                            final_usage.completion_tokens,
                            candidate,
                            ctx.usd_inr,
                        )
                        call_settled = True
                        await ctx.budget.settle(
                            call_reservation,
                            actual_inr=actual_inr,
                            actual_tok=final_usage.total_tokens,
                        )
                        if platform_res is not None:
                            platform_settled = True
                            await ctx.budget.settle(
                                platform_res,
                                actual_inr=actual_inr,
                                actual_tok=final_usage.total_tokens,
                            )
                        if ctx.redis_state.get("ok", True):
                            ctx.spawn_bg(safe_record_success(candidate, decision))
                        return CollectedCallResult(
                            provider=candidate.provider,
                            model=candidate.id,
                            fallback=(candidate.id != ctx.first_choice_id),
                            usage=final_usage,
                            output_text=_answer_text(buffered),
                            tool_calls=out_tcs,
                            buffered_chunks=buffered,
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
                        await ctx.breaker.release_probe(
                            candidate.provider, candidate.id, decision=decision
                        )
                        raise

                    if disconnected:
                        out_tcs = [
                            {"function": tc} for _, tc in sorted(tool_calls_by_idx.items())
                        ]
                        final_usage, _ = resolve_usage(
                            last_usage,
                            request_dict=call_req,
                            output_text="".join(text_parts),
                            output_tool_calls=out_tcs,
                            truncated=True,
                        )
                        actual_inr = calculate_cost_micro_inr(
                            final_usage.prompt_tokens,
                            final_usage.completion_tokens,
                            candidate,
                            ctx.usd_inr,
                        )
                        call_settled = True
                        ctx.spawn_bg(
                            ctx.budget.settle(
                                call_reservation,
                                actual_inr=actual_inr,
                                actual_tok=final_usage.total_tokens,
                            )
                        )
                        if platform_res is not None:
                            platform_settled = True
                            ctx.spawn_bg(
                                ctx.budget.settle(
                                    platform_res,
                                    actual_inr=actual_inr,
                                    actual_tok=final_usage.total_tokens,
                                )
                            )
                        if ctx.redis_state.get("ok", True):
                            ctx.spawn_bg(
                                ctx.breaker.release_probe(
                                    candidate.provider, candidate.id, decision=decision
                                )
                            )
                        await upstream.aclose()
                        return CollectedCallResult(
                            provider=candidate.provider,
                            model=candidate.id,
                            fallback=(candidate.id != ctx.first_choice_id),
                            usage=final_usage,
                            output_text="",
                            tool_calls=[],
                            disconnected=True,
                        )

                assert exc is not None
                if exc.kind == "invalid_json_output":
                    if ctx.redis_state.get("ok", True):
                        ctx.spawn_bg(
                            ctx.breaker.release_probe(
                                candidate.provider, candidate.id, decision=decision
                            )
                        )
                    call_settled = True
                    await ctx.budget.settle(call_reservation, actual_inr=0, actual_tok=0)
                    if platform_res is not None:
                        platform_settled = True
                        await ctx.budget.settle(platform_res, actual_inr=0, actual_tok=0)
                    return CollectedCallResult(
                        provider=candidate.provider,
                        model=candidate.id,
                        fallback=(candidate.id != ctx.first_choice_id),
                        usage=Usage(0, 0, 0),
                        output_text="",
                        tool_calls=[],
                        invalid_json_error=exc.message,
                        failed_generation=exc.failed_generation,
                    )

                if exc.kind == "bad_request":
                    if ctx.redis_state.get("ok", True):
                        ctx.spawn_bg(
                            ctx.breaker.release_probe(
                                candidate.provider, candidate.id, decision=decision
                            )
                        )
                    raise ctx.to_api_error(exc)

                if should_count_error(exc):
                    await safe_record_failure(
                        candidate,
                        decision,
                        retry_after_s=exc.retry_after,
                    )

                if ctx.should_retry(exc, attempt, decision):
                    delay = ctx.backoff_seconds(exc, attempt, ctx.rng_fn)
                    rem_after = ctx.deadline - time.monotonic()
                    if rem_after > 0:
                        sleep_time = min(delay, rem_after)
                        if sleep_time > 0:
                            t_sleep = time.perf_counter()
                            await ctx.sleep_fn(sleep_time)
                            ctx.add_wait_s(time.perf_counter() - t_sleep)
                        continue

                call_reasons.append(
                    f"{candidate.provider}/{candidate.id}: {exc.kind} ({exc.message})"
                )
                return None

            return None
        finally:
            if platform_res is not None and not platform_settled:
                ctx.spawn_bg(ctx.budget.settle(platform_res, actual_inr=0, actual_tok=0))

    try:
        for idx, candidate in enumerate(ctx.candidates):
            if ctx.deadline - time.monotonic() <= 0:
                call_reasons.append(
                    f"{candidate.provider}/{candidate.id}: request deadline exceeded"
                )
                break

            if ctx.chaos_provider is not None and candidate.provider == ctx.chaos_provider:
                if ctx.redis_state.get("ok", True):
                    ctx.spawn_bg(
                        safe_record_failure(
                            candidate,
                            team_id=ctx.team_id,
                            is_chaos=True,
                        )
                    )
                call_reasons.append(f"{candidate.provider}/{candidate.id}: chaos fail-provider")
                continue

            if candidate.provider not in ctx.adapters:
                call_reasons.append(
                    f"{candidate.provider}/{candidate.id}: provider not configured"
                )
                continue

            if ctx.redis_state.get("ok", True):
                decision = await ctx.breaker.check(
                    candidate.provider, candidate.id, is_chaos=False
                )
                if decision.redis_failed:
                    ctx.redis_state["ok"] = False
            else:
                decision = BreakerDecision(allowed=True, state="bypassed")

            if not decision.allowed:
                call_open_breakers.append((decision.open_until_ms, candidate))
                call_reasons.append(
                    f"{candidate.provider}/{candidate.id}: circuit breaker {decision.state}"
                )
                continue

            paid_ok, platform_res = await ctx.reserve_paid(
                candidate,
                in_tokens=call_in_tok,
                out_cap=call_out_cap,
                reasons=call_reasons,
            )
            if not paid_ok:
                if ctx.redis_state.get("ok", True):
                    ctx.spawn_bg(
                        ctx.breaker.release_probe(
                            candidate.provider, candidate.id, decision=decision
                        )
                    )
                continue

            has_more = any(
                c.provider in ctx.adapters and c.provider != ctx.chaos_provider
                for c in ctx.candidates[idx + 1 :]
            ) or bool(call_open_breakers)

            res = await try_candidate(
                candidate,
                decision,
                platform_res=platform_res,
                allow_retry=True,
                has_more_candidates=has_more,
            )
            if res is not None:
                return res

        if call_open_breakers and ctx.deadline - time.monotonic() > 0:
            call_open_breakers.sort(key=lambda item: item[0])
            _until, recovery_candidate = call_open_breakers[0]
            paid_ok, platform_res = await ctx.reserve_paid(
                recovery_candidate,
                in_tokens=call_in_tok,
                out_cap=call_out_cap,
                reasons=call_reasons,
            )
            if paid_ok:
                res = await try_candidate(
                    recovery_candidate,
                    BreakerDecision(allowed=True, state="forced_probe"),
                    platform_res=platform_res,
                    allow_retry=False,
                    has_more_candidates=False,
                )
                if res is not None:
                    return res

        summary = "; ".join(call_reasons) if call_reasons else "no providers available"
        raise APIError(
            503,
            "all_providers_failed",
            f"All providers failed: {summary}",
        )
    finally:
        if not call_settled:
            ctx.spawn_bg(ctx.budget.settle(call_reservation, actual_inr=0, actual_tok=0))



