"""Checks that JSON answers match the client's schema, and repairs them once.

Used by ``gateway/pipeline.py`` when ``response_format`` asks for JSON. The client's schema
is checked before any provider is called. Afterwards the answer is cleaned and validated,
and if it is wrong the model gets one chance to correct it.

References to remote schemas are never downloaded, because a client could use them to make
this server call internal addresses.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
import time
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import dataclass, replace
from typing import Any

import jsonschema
import jsonschema.validators
from fastapi import Response
from fastapi.responses import JSONResponse, StreamingResponse
from referencing import Registry, Resource
from referencing.exceptions import Unresolvable
from referencing.jsonschema import DRAFT202012

from gateway.execution import CallContext, CollectedCallResult, ProviderCall, TeamHold
from gateway.providers.base import StreamChunk, Usage
from gateway.traces import trace_replayed_sse_stream
from shared.schemas import APIError

SETTLE_WAIT_S = 0.25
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


def _plain_payload(
    result: CollectedCallResult, cleaned_text: str | None, usage: Usage, *, repaired: bool
) -> dict[str, Any]:
    """Return the provider's response body with clean JSON and the usage of all calls."""
    payload = copy.deepcopy(result.payload or {})
    choices = payload.get("choices")
    if cleaned_text is not None and isinstance(choices, list) and choices:
        choices[0]["message"]["content"] = cleaned_text
    if repaired:
        payload["usage"] = {
            "prompt_tokens": usage.prompt_tokens,
            "completion_tokens": usage.completion_tokens,
            "total_tokens": usage.total_tokens,
        }
    return payload


def _check_answer(
    result: CollectedCallResult, spec: SchemaSpec
) -> tuple[str | None, str | None]:
    """Return ``(clean_json, problem)`` for one answer.

    One of them is always None. Both are None for tool calls, which contain no JSON answer.
    """
    if result.tool_calls:
        return None, None
    if result.invalid_json_error is not None:
        return None, result.invalid_json_error
    outcome = _validate_call(result, spec)
    if outcome.valid:
        return outcome.cleaned_text, None
    return None, outcome.error_reason or "Output did not match schema."


async def run_schema_completion(
    ctx: CallContext,
    spec: SchemaSpec,
    request: dict[str, Any],
    hold: TeamHold,
    *,
    stream: bool,
    include_usage: bool,
    on_valid_answer: Callable[
        [str, str, str, Usage, str | None, list[dict[str, Any]]],
        Coroutine[Any, Any, Any],
    ]
    | None = None,
) -> Response:
    """Get an answer, check it against the schema, and repair it at most once.

    Streams are collected first and sent only when valid, so a failure is still a proper
    HTTP error. Both calls are charged, and the client sees their combined usage.

    Raises:
        APIError: 422 ``schema_validation_failed`` if the repair is also invalid, 429 if the
            budget cannot cover a repair, or 503 if no provider answers.
    """
    result = await ProviderCall(ctx, request, hold, stream=stream, json_mode=True).run()
    if ctx.recorder is not None:
        ctx.recorder.set_winner(
            provider=result.provider, model=result.model, fallback=result.fallback
        )
    if result.disconnected:
        if ctx.recorder is not None:
            ctx.recorder.finish(
                status=499,
                error_code="client_disconnected",
                response_text=result.output_text or None,
            )
        return Response(status_code=499, headers={"X-Tomato-Trace-Id": ctx.trace_id})
    usage = result.usage
    clean_json, problem = _check_answer(result, spec)

    repaired = problem is not None
    if repaired:
        repair_request = build_repair_request(
            request,
            previous_answer=result.failed_generation or result.output_text,
            validation_error=problem,
        )
        if result.settlement is not None:
            # Free the first reservation before making another, but do not wait on a slow Redis.
            await asyncio.wait({result.settlement}, timeout=SETTLE_WAIT_S)
        repair_hold = await ctx.reserve_team(repair_request)
        result = await ProviderCall(
            ctx, repair_request, repair_hold, stream=stream, json_mode=True
        ).run()
        if ctx.recorder is not None:
            ctx.recorder.set_winner(
                provider=result.provider, model=result.model, fallback=result.fallback
            )
        if result.disconnected:
            if ctx.recorder is not None:
                ctx.recorder.finish(
                    status=499,
                    error_code="client_disconnected",
                    response_text=result.output_text or None,
                )
            return Response(status_code=499, headers={"X-Tomato-Trace-Id": ctx.trace_id})
        usage = combine_usage(usage, result.usage)
        clean_json, problem = _check_answer(result, spec)
        if problem is not None:
            if ctx.recorder is not None:
                ctx.recorder.set_response_text(result.failed_generation or result.output_text or None)
            raise APIError(
                422,
                "schema_validation_failed",
                "Model output failed JSON schema validation after repair: "
                f"{_shorten(problem)}",
            )

    headers = ctx.headers(result.provider, result.model, fallback=result.fallback)
    final_text = clean_json
    if final_text is None and result.tool_calls:
        final_text = json.dumps(result.tool_calls, ensure_ascii=False)
    if on_valid_answer is not None and clean_json is not None:
        ctx.spawn(
            on_valid_answer(
                clean_json,
                result.provider,
                result.model,
                usage,
                result.finish_reason or "stop",
                result.tool_calls,
            )
        )
    if not stream:
        payload = _plain_payload(result, clean_json, usage, repaired=repaired)
        if ctx.recorder is not None:
            ctx.recorder.finish(status=200, response_text=final_text)
        return JSONResponse(status_code=200, content=payload, headers=headers)
    if clean_json is None:
        events = replay_buffered_chunks_as_sse(
            result.buffered_chunks or [], include_usage=include_usage
        )
    else:
        events = replay_json_as_sse(
            content=clean_json, model_id=result.model, usage=usage, include_usage=include_usage
        )
    traced_events = trace_replayed_sse_stream(
        events,
        recorder=ctx.recorder,
        raw_request=ctx.raw_request,
        response_text=final_text,
    )
    return StreamingResponse(
        traced_events, status_code=200, media_type="text/event-stream", headers=headers
    )
