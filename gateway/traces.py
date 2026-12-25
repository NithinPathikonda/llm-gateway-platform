"""Request trace recorder, PII/Unicode sanitizer, and bounded Redis Stream exporter.

Every authenticated ``POST /v1/chat/completions`` request creates one ``TraceRecorder``
immediately after API-key verification and finishes it at most once — whether the request
succeeds, hits the semantic cache, fails validation/guardrails/budgets/providers, breaks
mid-stream, disconnects, or hits an unexpected 500 error.

Hot-path guarantees:
- ``recorder.finish()`` uses ``put_nowait`` only (never ``await``).
- When the 5,000-entry in-memory queue is full, new traces are dropped and counted.
- A single background task batches queued traces into the Redis ``traces`` stream
  (``MAXLEN ~ 10000``) with short timeouts and exponential retry backoff.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from gateway.auth import AuthContext
from shared.pii import redact_text

logger = logging.getLogger(__name__)

TRACE_QUEUE_MAXSIZE = 5000
TRACE_STREAM_KEY = "traces"
TRACE_STREAM_MAXLEN = 10_000
DROPPED_TRACES_KEY = "traces:stats:dropped"
SKIPPED_TRACES_KEY = "traces:stats:skipped"

MAX_TEXT_BYTES = 4096
# Longer request strings are cut to this before cleaning, so a huge message cannot hold up
# other requests. The stored text is always shorter than this.
MAX_CLEANED_CHARS = 16_384
SEND_BATCH_SIZE = 100
REDIS_SEND_TIMEOUT_S = 1.5
INITIAL_RETRY_DELAY_S = 0.2
MAX_RETRY_DELAY_S = 3.0

_TRACE_GROUP_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")
_PLACEHOLDER_PREFIXES = ("[EMAIL]", "[UPI]", "[CARD]", "[PAN]", "[AADHAAR]", "[PHONE]")

# Closed set of short fixed outcome words for attempts[].outcome; raw upstream error
# messages are never stored here.
_ERROR_KIND_TO_OUTCOME: dict[str, str] = {
    "rate_limit": "rate_limit",
    "auth": "auth_error",
    "server_error": "server_error",
    "bad_request": "bad_request",
    "timeout": "timeout",
    "connection": "connection_error",
    "stream_error": "stream_error",
    "provider_error": "provider_error",
    "invalid_json_output": "invalid_json",
}


def map_error_kind_to_outcome(kind: str) -> str:
    """Convert a ``ProviderError.kind`` into a short fixed outcome token."""
    return _ERROR_KIND_TO_OUTCOME.get(kind, "provider_error")


def clean_pg_text(value: str) -> str:
    """Strip NUL bytes and replace lone UTF-16 surrogates that Postgres rejects.

    Postgres ``TEXT`` and ``JSONB`` columns reject ``\\x00`` (even when JSON-escaped as
    ``\\u0000``), so cleaning strings before serialization prevents one malformed request
    from poisoning a batch insert.
    """
    if not value:
        return ""
    cleaned = value.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    return cleaned.replace("\x00", "")


def sanitize_trace_group(raw_header: str | None) -> str | None:
    """Validate and PII-redact ``X-Tomato-Trace-Group`` (up to 64 ``[A-Za-z0-9._:-]`` chars).

    Any value outside the allowed character set or length limit is ignored (returns None).
    """
    if not raw_header:
        return None
    candidate = clean_pg_text(raw_header).strip()
    if not candidate or not _TRACE_GROUP_RE.match(candidate):
        return None
    redacted = redact_text(candidate)
    return redacted[:64] if redacted else None


def _truncate_utf8(text: str, max_bytes: int) -> str:
    """Truncate ``text`` to at most ``max_bytes`` UTF-8 bytes without splitting characters.

    If the cut lands inside a redaction tag such as ``[PHONE]``, trims back to ``[`` before
    appending ``...`` so tags are never left half-written.
    """
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    if max_bytes <= 3:
        return "." * max(0, max_bytes)

    prefix = encoded[: max_bytes - 3].decode("utf-8", errors="ignore")
    last_bracket = prefix.rfind("[")
    if last_bracket != -1 and (len(prefix) - last_bracket) < 10:
        tail = prefix[last_bracket:]
        if any(tag.startswith(tail) for tag in _PLACEHOLDER_PREFIXES):
            prefix = prefix[:last_bracket]
    return prefix + "..."


def sanitize_trace_response(
    raw_response: str | None,
    *,
    max_bytes: int = MAX_TEXT_BYTES,
) -> str | None:
    """Clean Unicode/NULs, redact PII first, and cap ``raw_response`` to ``max_bytes`` second.

    Redacting before truncation ensures a phone number or email straddling the 4 KB boundary
    is replaced in full before any bytes are cut off.
    """
    if raw_response is None:
        return None
    cleaned = clean_pg_text(raw_response)
    redacted = redact_text(cleaned)
    return _truncate_utf8(redacted, max_bytes)


def _clean_and_redact_tree(node: Any, *, string_byte_cap: int | None = None) -> Any:
    """Recursively strip NULs/invalid Unicode, re-redact PII, and optionally shorten strings."""
    if isinstance(node, str):
        safe = redact_text(clean_pg_text(node[:MAX_CLEANED_CHARS]))
        if string_byte_cap is not None:
            return _truncate_utf8(safe, string_byte_cap)
        return safe
    if isinstance(node, bool) or node is None or isinstance(node, (int, float)):
        return node
    if isinstance(node, list):
        return [_clean_and_redact_tree(item, string_byte_cap=string_byte_cap) for item in node]
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            safe_k = redact_text(clean_pg_text(str(k)))
            if string_byte_cap is not None:
                safe_k = _truncate_utf8(safe_k, min(128, string_byte_cap))
            out[safe_k] = _clean_and_redact_tree(v, string_byte_cap=string_byte_cap)
        return out
    return redact_text(clean_pg_text(str(node)))


def sanitize_trace_request(
    redacted_request: dict[str, Any] | None,
    *,
    max_bytes: int = MAX_TEXT_BYTES,
) -> dict[str, Any] | None:
    """Return a NUL-free, PII-redacted, valid JSON dict capped to ~``max_bytes`` UTF-8 bytes.

    Returns ``None`` if the request failed before PII redaction ran. The input was already
    redacted in full by the pipeline, so cutting its long strings cannot expose part of a
    phone number or email.
    """
    if redacted_request is None:
        return None

    cleaned = _clean_and_redact_tree(copy.deepcopy(redacted_request))
    encoded = json.dumps(cleaned, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) <= max_bytes:
        return cleaned

    # Progressively tighten per-string caps while keeping the full dict valid JSON.
    for str_cap in (1024, 512, 256, 128, 64):
        shrunk = _clean_and_redact_tree(cleaned, string_byte_cap=str_cap)
        shrunk_bytes = json.dumps(shrunk, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(shrunk_bytes) <= max_bytes:
            return shrunk

    # Fallback for huge arrays (e.g. hundreds of messages/tools): keep compact valid JSON summary.
    raw_messages = cleaned.get("messages") if isinstance(cleaned.get("messages"), list) else []
    compact_messages = [
        _clean_and_redact_tree(m, string_byte_cap=96) for m in raw_messages[:8]
    ]
    summary: dict[str, Any] = {
        "model": _truncate_utf8(str(cleaned.get("model", "auto")), 128),
        "messages": compact_messages,
        "message_count": len(raw_messages),
        "_truncated": True,
    }
    while (
        compact_messages
        and len(json.dumps(summary, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        > max_bytes
    ):
        compact_messages.pop()
    return summary


class TraceExporter:
    """Bounded non-blocking trace queue drained to a Redis Stream by one background task."""

    def __init__(
        self,
        redis_client: Any = None,
        *,
        maxsize: int = TRACE_QUEUE_MAXSIZE,
        stream_key: str = TRACE_STREAM_KEY,
        stream_maxlen: int = TRACE_STREAM_MAXLEN,
        batch_size: int = SEND_BATCH_SIZE,
        send_timeout_s: float = REDIS_SEND_TIMEOUT_S,
        sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        """Create the bounded ``asyncio.Queue`` without starting network I/O yet."""
        self._redis = redis_client
        self._queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=maxsize)
        self._stream_key = stream_key
        self._stream_maxlen = stream_maxlen
        self._batch_size = max(1, batch_size)
        self._send_timeout_s = send_timeout_s
        self._sleep_fn = sleep_fn

        self.dropped_count: int = 0
        self._pending_dropped: int = 0
        self._stopping = False
        self._wakeup = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    @property
    def qsize(self) -> int:
        """Return the current number of queued traces waiting in memory."""
        return self._queue.qsize()

    def set_redis(self, redis_client: Any) -> None:
        """Attach or update the Redis client."""
        self._redis = redis_client

    def start(self) -> None:
        """Start the single background sender loop if it is not already running."""
        if self._task is None:
            self._stopping = False
            self._task = asyncio.create_task(self._run_loop())

    def enqueue(self, trace: dict[str, Any]) -> bool:
        """Enqueue one finished trace immediately via ``put_nowait``.

        Never awaits. When the queue is at capacity, drops the trace, increments
        ``dropped_count``, and returns False.
        """
        try:
            self._queue.put_nowait(trace)
            self._wakeup.set()
            return True
        except asyncio.QueueFull:
            self.dropped_count += 1
            self._pending_dropped += 1
            return False

    def _drain_batch(self) -> list[dict[str, Any]]:
        """Pop up to ``_batch_size`` traces currently waiting in the queue."""
        batch: list[dict[str, Any]] = []
        while len(batch) < self._batch_size:
            try:
                batch.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return batch

    async def _send_to_redis(self, batch: list[dict[str, Any]], dropped_delta: int) -> bool:
        """Write ``batch`` to the Redis stream and sync any newly dropped trace count.

        Returns True on success, False on Redis error/timeout so the caller retries.
        """
        if not batch and dropped_delta <= 0:
            return True
        if self._redis is None or not hasattr(self._redis, "xadd"):
            # Lightweight in-memory unit-test stubs without Redis Streams drop silently.
            return True

        try:
            async with asyncio.timeout(self._send_timeout_s):
                if hasattr(self._redis, "pipeline"):
                    pipe = self._redis.pipeline(transaction=False)
                    for item in batch:
                        payload_str = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                        pipe.xadd(
                            self._stream_key,
                            {"payload": payload_str},
                            maxlen=self._stream_maxlen,
                            approximate=True,
                        )
                    if dropped_delta > 0:
                        pipe.incrby(DROPPED_TRACES_KEY, dropped_delta)
                    await pipe.execute()
                else:
                    for item in batch:
                        payload_str = json.dumps(item, ensure_ascii=False, separators=(",", ":"))
                        await self._redis.xadd(
                            self._stream_key,
                            {"payload": payload_str},
                            maxlen=self._stream_maxlen,
                            approximate=True,
                        )
                    if dropped_delta > 0 and hasattr(self._redis, "incrby"):
                        await self._redis.incrby(DROPPED_TRACES_KEY, dropped_delta)
            return True
        except Exception as exc:  # noqa: BLE001 - never crash sender task or leak Redis URL
            logger.warning("Trace stream write failed (%s); will retry", type(exc).__name__)
            return False

    async def _run_loop(self) -> None:
        """Continuously batch and ship queued traces to Redis with growing retry delays."""
        pending_batch: list[dict[str, Any]] = []
        retry_delay = INITIAL_RETRY_DELAY_S

        while True:
            if not pending_batch:
                pending_batch = self._drain_batch()

            dropped_snapshot = self._pending_dropped
            if not pending_batch and dropped_snapshot <= 0:
                if self._stopping:
                    return
                self._wakeup.clear()
                if self._queue.empty() and not self._stopping:
                    await self._wakeup.wait()
                continue

            ok = await self._send_to_redis(pending_batch, dropped_snapshot)
            if ok:
                pending_batch = []
                self._pending_dropped = max(0, self._pending_dropped - dropped_snapshot)
                retry_delay = INITIAL_RETRY_DELAY_S
            else:
                if self._stopping:
                    await self._sleep_fn(min(0.25, retry_delay))
                else:
                    await self._sleep_fn(retry_delay)
                retry_delay = min(MAX_RETRY_DELAY_S, retry_delay * 2.0)

    async def shutdown(self, *, timeout_s: float = 5.0) -> None:
        """Flush queued traces to Redis for at most ``timeout_s`` seconds, then stop."""
        self._stopping = True
        self._wakeup.set()
        if self._task is None:
            # Flush once synchronously-scheduled if start() was never called.
            batch = self._drain_batch()
            if batch or self._pending_dropped > 0:
                try:
                    async with asyncio.timeout(timeout_s):
                        ok = await self._send_to_redis(batch, self._pending_dropped)
                        if ok:
                            self._pending_dropped = 0
                except TimeoutError:
                    pass
            return

        try:
            async with asyncio.timeout(timeout_s):
                await self._task
        except TimeoutError:
            logger.warning("Trace queue flush reached %.1fs cap on shutdown", timeout_s)
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        finally:
            self._task = None


class TraceRecorder:
    """Mutable per-request trace builder created right after authentication and finished once."""

    def __init__(
        self,
        *,
        auth_ctx: AuthContext,
        exporter: TraceExporter | None,
        request_start: float,
        raw_trace_group: str | None = None,
        trace_id: str | None = None,
    ) -> None:
        """Initialize immutable identity fields at the start of an authenticated chat request."""
        self.trace_id: str = trace_id or f"tr_{uuid.uuid4().hex[:16]}"
        self.team_id: int = auth_ctx.team_id
        self.key_id: int = auth_ctx.key_id
        self.trace_group: str | None = sanitize_trace_group(raw_trace_group)
        self.ts_iso: str = datetime.now(timezone.utc).isoformat()

        self._exporter = exporter
        self._request_start = request_start
        self._is_stream = False
        self._finished = False

        self.route: str | None = None
        self.policy: str | None = None
        self.requested_model: str | None = None
        self.provider: str | None = None
        self.model: str | None = None
        self.prompt_name: str | None = None
        self.prompt_version: int | None = None
        # Requests rejected before the lookup never used the cache, so they are not misses.
        self.cache_status: str = "BYPASS"
        self.fallback: bool = False

        self.input_tokens: int = 0
        self.output_tokens: int = 0
        self.usage_estimated: bool = False
        self.cost_micro_inr: int = 0

        self.excluded_wait_s: float = 0.0
        self._locked_overhead_ms: int | None = None
        self.ttft_ms: int | None = None

        self.attempts: list[dict[str, Any]] = []
        self._redacted_request: dict[str, Any] | None = None
        self._raw_response: str | None = None

    @property
    def finished(self) -> bool:
        """Return True once ``finish()`` has queued this request's single trace."""
        return self._finished

    def set_request_meta(
        self,
        *,
        requested_model: str,
        is_stream: bool,
    ) -> None:
        """Record the client's requested model string and whether ``stream=true``."""
        self.requested_model = _truncate_utf8(redact_text(clean_pg_text(requested_model)), 128)
        self._is_stream = bool(is_stream)

    def set_route(self, route_name: str, policy: str) -> None:
        """Record the resolved team route name and routing policy."""
        self.route = clean_pg_text(route_name)[:64]
        self.policy = clean_pg_text(policy)[:32]

    def set_prompt(self, name: str, version: int) -> None:
        """Record which saved prompt and version this request used."""
        self.prompt_name = name
        self.prompt_version = version

    def set_redacted_request(self, redacted_request: dict[str, Any]) -> None:
        """Attach the already-redacted request body (only called after PII redaction succeeds)."""
        self._redacted_request = redacted_request

    def set_response_text(self, text: str | None) -> None:
        """Attach the model's visible response text (re-redacted and capped during ``finish``)."""
        self._raw_response = text

    def set_winner(
        self,
        *,
        provider: str | None,
        model: str | None,
        fallback: bool = False,
        cache_status: str | None = None,
    ) -> None:
        """Record the provider/model that answered and whether fallback or cache was used."""
        if provider is not None:
            self.provider = clean_pg_text(provider)[:64]
        if model is not None:
            self.model = clean_pg_text(model)[:128]
        self.fallback = bool(fallback)
        if cache_status is not None:
            self.cache_status = cache_status

    def add_charge(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cost_micro_inr: int,
        usage_estimated: bool,
    ) -> None:
        """Accumulate the exact tokens and micro-rupees settled against the team's budget.

        Called directly from ``ProviderCall.charge()`` so multi-call schema repairs and
        truncated streams match budget settlement 1-for-1, while cache hits stay at 0.
        """
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))
        self.cost_micro_inr += max(0, int(cost_micro_inr))
        if usage_estimated:
            self.usage_estimated = True

    def add_attempt(
        self,
        *,
        provider: str,
        model: str,
        outcome: str,
        ms: int,
    ) -> int:
        """Append one upstream attempt with a fixed outcome word and return its list index."""
        entry = {
            "provider": clean_pg_text(provider)[:64],
            "model": clean_pg_text(model)[:128],
            "outcome": clean_pg_text(outcome)[:32],
            "ms": max(0, int(ms)),
        }
        self.attempts.append(entry)
        return len(self.attempts) - 1

    def update_attempt(self, index: int, *, outcome: str, ms: int) -> None:
        """Update an in-flight stream attempt's final outcome and total duration."""
        if 0 <= index < len(self.attempts):
            self.attempts[index]["outcome"] = clean_pg_text(outcome)[:32]
            self.attempts[index]["ms"] = max(0, int(ms))

    def mark_first_stream_byte(self) -> None:
        """Record ``ttft_ms`` once when the first content SSE chunk is yielded (streams only)."""
        if self._is_stream and self.ttft_ms is None:
            self.ttft_ms = max(0, int((time.perf_counter() - self._request_start) * 1000))

    def lock_overhead_ms(self, excluded_wait_s: float | None = None) -> int:
        """Compute and lock ``overhead_ms`` so the HTTP header and trace row match exactly."""
        if excluded_wait_s is not None:
            self.excluded_wait_s = excluded_wait_s
        elapsed_s = time.perf_counter() - self._request_start
        overhead = max(0, int((elapsed_s - self.excluded_wait_s) * 1000))
        self._locked_overhead_ms = overhead
        return overhead

    def finish(
        self,
        *,
        status: int,
        error_code: str | None = None,
        response_text: str | None = None,
    ) -> dict[str, Any] | None:
        """Finalize and synchronously enqueue the trace via ``put_nowait``. Idempotent."""
        if self._finished:
            return None
        self._finished = True
        try:
            return self._build_and_enqueue(status, error_code, response_text)
        except Exception as exc:  # noqa: BLE001 - a trace problem must never fail a request
            logger.warning("Trace could not be recorded (%s)", type(exc).__name__)
            return None

    def _build_and_enqueue(
        self,
        status: int,
        error_code: str | None,
        response_text: str | None,
    ) -> dict[str, Any]:
        """Build the trace row from everything recorded so far and queue it."""
        if response_text is not None:
            self._raw_response = response_text

        latency_ms = max(0, int((time.perf_counter() - self._request_start) * 1000))
        overhead_ms = (
            self._locked_overhead_ms
            if self._locked_overhead_ms is not None
            else max(0, int(((time.perf_counter() - self._request_start) - self.excluded_wait_s) * 1000))
        )

        record: dict[str, Any] = {
            "id": self.trace_id,
            "team_id": self.team_id,
            "key_id": self.key_id,
            "trace_group": self.trace_group,
            "ts": self.ts_iso,
            "route": self.route,
            "policy": self.policy,
            "requested_model": self.requested_model,
            "provider": self.provider,
            "model": self.model,
            "prompt_name": self.prompt_name,
            "prompt_version": self.prompt_version,
            "status": int(status),
            "error_code": clean_pg_text(error_code)[:64] if error_code else None,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "usage_estimated": self.usage_estimated,
            "cost_micro_inr": self.cost_micro_inr,
            "latency_ms": latency_ms,
            "ttft_ms": self.ttft_ms if self._is_stream else None,
            "overhead_ms": overhead_ms,
            "cache_status": self.cache_status,
            "fallback": self.fallback,
            "attempts": self.attempts,
            "redacted_request": sanitize_trace_request(self._redacted_request),
            "redacted_response": sanitize_trace_response(self._raw_response),
        }
        if self._exporter is not None:
            self._exporter.enqueue(record)
        return record


async def trace_replayed_sse_stream(
    events: AsyncIterator[str],
    *,
    recorder: TraceRecorder | None,
    raw_request: Any,
    response_text: str | None,
) -> AsyncIterator[str]:
    """Wrap a replayed SSE stream (cache hit or validated JSON schema) to finish its trace.

    Records ``ttft_ms`` on the first non-``[DONE]`` chunk, detects client disconnect if
    the stream is closed before ``[DONE]``, and calls ``recorder.finish()`` in ``finally``.
    """
    saw_done = False
    try:
        async for event in events:
            if await raw_request.is_disconnected():
                return
            if recorder is not None and not event.startswith("data: [DONE]"):
                recorder.mark_first_stream_byte()
            if event.startswith("data: [DONE]"):
                saw_done = True
            yield event
    finally:
        if recorder is not None and not recorder.finished:
            if saw_done:
                recorder.finish(status=200, response_text=response_text)
            else:
                recorder.finish(
                    status=499,
                    error_code="client_disconnected",
                    response_text=response_text,
                )
