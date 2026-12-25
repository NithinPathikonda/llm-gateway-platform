"""Redis Stream consumer group worker that persists request traces into Postgres.

Design guarantees:
- Reads via a consumer group created at ID ``0`` with ``MKSTREAM``, recreating the group
  automatically if Redis was wiped (``NOGROUP``).
- Uses ``BLOCK 1000`` ms (shorter than the 3-second Redis socket timeout) and touches
  Postgres **only** when messages arrive, allowing Neon to sleep during idle periods.
- Inserts in batches with ``ON CONFLICT (id) DO NOTHING`` and calls ``XACK`` strictly
  after the Postgres transaction commits.
- Reclaims messages left unacknowledged by crashed workers via ``XAUTOCLAIM`` on startup
  and at regular intervals.
- Keeps messages unacknowledged with exponential backoff whenever Postgres is down.
- Falls back to row-by-row insertion if a batch fails validation/constraints, nulling out
  deleted ``key_id`` / ``team_id`` foreign keys and skipping/counting unrecoverable rows
  while logging only the error class name.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

import asyncpg
from redis.exceptions import ResponseError

from shared.db import db_connection

logger = logging.getLogger(__name__)

TRACE_STREAM_KEY = "traces"
TRACE_GROUP_NAME = "trace_workers"
SKIPPED_TRACES_KEY = "traces:stats:skipped"

# Must stay strictly below shared/redis.py's 3.0 s socket_timeout.
READ_BLOCK_MS = 1000
BATCH_COUNT = 100
DEFAULT_MIN_IDLE_MS = 30_000
DEFAULT_RECLAIM_INTERVAL_S = 15.0
DB_INSERT_TIMEOUT_S = 5.0
REDIS_OP_TIMEOUT_S = 2.0
INITIAL_BACKOFF_S = 0.5
MAX_BACKOFF_S = 10.0

INSERT_TRACE_SQL = """
INSERT INTO traces (
    id,
    team_id,
    key_id,
    trace_group,
    ts,
    route,
    policy,
    requested_model,
    provider,
    model,
    prompt_name,
    prompt_version,
    status,
    error_code,
    input_tokens,
    output_tokens,
    usage_estimated,
    cost_micro_inr,
    latency_ms,
    ttft_ms,
    overhead_ms,
    cache_status,
    fallback,
    attempts,
    redacted_request,
    redacted_response
)
VALUES (
    $1, $2, $3, $4, $5,
    $6, $7, $8, $9, $10,
    $11, $12, $13, $14,
    $15, $16, $17, $18,
    $19, $20, $21, $22, $23,
    $24::jsonb, $25::jsonb, $26
)
ON CONFLICT (id) DO NOTHING
"""

_TRANSIENT_DB_ERRORS = (
    TimeoutError,
    OSError,
    ConnectionError,
    asyncpg.PostgresConnectionError,
    asyncpg.FatalPostgresError,
    asyncpg.InterfaceError,
    asyncpg.TooManyConnectionsError,
    asyncpg.CannotConnectNowError,
)


def is_transient_db_error(exc: BaseException) -> bool:
    """Return True if ``exc`` represents a temporary Postgres connectivity/timeout outage."""
    return isinstance(exc, _TRANSIENT_DB_ERRORS)


def _clean_str(val: Any) -> str | None:
    """Return a NUL-free valid UTF-8 string, or None."""
    if val is None:
        return None
    text = str(val).encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    return text.replace("\x00", "")


def _clean_json_text(val: Any) -> str | None:
    """Serialize ``val`` as NUL-free JSON text suitable for ``::jsonb``, or None."""
    if val is None:
        return None
    raw = json.dumps(val, ensure_ascii=False, separators=(",", ":"))
    cleaned = raw.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
    # Strip both raw NULs and JSON-escaped \u0000 sequences, which Postgres JSONB rejects.
    return cleaned.replace("\x00", "").replace("\\u0000", "")


def _parse_ts(raw_ts: Any) -> datetime:
    """Parse an ISO-8601 timestamp into a timezone-aware UTC ``datetime``."""
    if isinstance(raw_ts, datetime):
        return raw_ts if raw_ts.tzinfo is not None else raw_ts.replace(tzinfo=timezone.utc)
    if isinstance(raw_ts, str) and raw_ts.strip():
        dt = datetime.fromisoformat(raw_ts.strip())
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    return datetime.now(timezone.utc)


def parse_trace_row(raw_fields: dict[Any, Any]) -> tuple[Any, ...]:
    """Decode one Redis Stream entry dict into the 26-column ``INSERT_TRACE_SQL`` tuple.

    Raises:
        ValueError, KeyError, TypeError: If the payload is malformed or missing required
            fields such as ``id`` or ``status``.
    """
    payload_raw = raw_fields.get("payload")
    if payload_raw is None and b"payload" in raw_fields:
        payload_raw = raw_fields[b"payload"]
    if isinstance(payload_raw, (bytes, bytearray)):
        payload_raw = payload_raw.decode("utf-8", errors="replace")
    if not isinstance(payload_raw, str):
        raise ValueError("Missing trace payload string")

    data = json.loads(payload_raw)
    if not isinstance(data, dict):
        raise ValueError("Trace payload must be a JSON object")

    trace_id = _clean_str(data.get("id"))
    if not trace_id:
        raise ValueError("Trace id is required")

    if data.get("status") is None or isinstance(data.get("status"), bool):
        raise ValueError("Trace status integer is required")
    status = int(data["status"])

    team_id = int(data["team_id"]) if data.get("team_id") is not None else None
    key_id = int(data["key_id"]) if data.get("key_id") is not None else None
    prompt_ver = int(data["prompt_version"]) if data.get("prompt_version") is not None else None
    ttft_ms = int(data["ttft_ms"]) if data.get("ttft_ms") is not None else None

    attempts = data.get("attempts")
    if not isinstance(attempts, list):
        attempts = []
    attempts_json = _clean_json_text(attempts) or "[]"

    redacted_req = data.get("redacted_request")
    if redacted_req is not None and not isinstance(redacted_req, dict):
        raise ValueError("redacted_request must be an object or null")
    redacted_req_json = _clean_json_text(redacted_req)

    return (
        trace_id,
        team_id,
        key_id,
        _clean_str(data.get("trace_group")),
        _parse_ts(data.get("ts")),
        _clean_str(data.get("route")),
        _clean_str(data.get("policy")),
        _clean_str(data.get("requested_model")),
        _clean_str(data.get("provider")),
        _clean_str(data.get("model")),
        _clean_str(data.get("prompt_name")),
        prompt_ver,
        status,
        _clean_str(data.get("error_code")),
        int(data.get("input_tokens") or 0),
        int(data.get("output_tokens") or 0),
        bool(data.get("usage_estimated", False)),
        int(data.get("cost_micro_inr") or 0),
        int(data.get("latency_ms") or 0),
        ttft_ms,
        int(data.get("overhead_ms") or 0),
        _clean_str(data.get("cache_status")) or "MISS",
        bool(data.get("fallback", False)),
        attempts_json,
        redacted_req_json,
        _clean_str(data.get("redacted_response")),
    )


def _with_nullable_fks(
    row: tuple[Any, ...],
    *,
    team_id: int | None,
    key_id: int | None,
) -> tuple[Any, ...]:
    """Return a copy of a 26-column trace tuple with ``team_id`` and ``key_id`` replaced."""
    return (row[0], team_id, key_id, *row[3:])


class TraceWorker:
    """Consumes ``traces`` from Redis Streams and commits them to Postgres reliably."""

    def __init__(
        self,
        *,
        redis_client: Any,
        db_pool: Any,
        stream_key: str = TRACE_STREAM_KEY,
        group_name: str = TRACE_GROUP_NAME,
        consumer_name: str | None = None,
        batch_size: int = BATCH_COUNT,
        block_ms: int = READ_BLOCK_MS,
        min_idle_ms: int = DEFAULT_MIN_IDLE_MS,
        reclaim_interval_s: float = DEFAULT_RECLAIM_INTERVAL_S,
        db_timeout_s: float = DB_INSERT_TIMEOUT_S,
        sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        """Configure stream names, consumer identity, and timing limits."""
        if block_ms >= 3000:
            raise ValueError("block_ms must be shorter than the 3000 ms Redis socket timeout.")
        self._redis = redis_client
        self._db_pool = db_pool
        self.stream_key = stream_key
        self.group_name = group_name
        self.consumer_name = (
            consumer_name or f"worker-{socket.gethostname()}-{os.getpid()}"
        )
        self.batch_size = max(1, batch_size)
        self.block_ms = max(1, block_ms)
        self.min_idle_ms = max(0, min_idle_ms)
        self.reclaim_interval_s = max(0.1, reclaim_interval_s)
        self.db_timeout_s = db_timeout_s
        self._sleep_fn = sleep_fn

        self.inserted_batches: int = 0
        self.skipped_count: int = 0
        self._unacked_buffer: list[tuple[str, dict[Any, Any]]] = []

    def set_db_pool(self, db_pool: Any) -> None:
        """Attach or replace the Postgres pool."""
        self._db_pool = db_pool

    async def ensure_group(self) -> None:
        """Create the consumer group at ID ``0`` with ``MKSTREAM`` if it does not exist."""
        try:
            await self._redis.xgroup_create(
                self.stream_key,
                self.group_name,
                id="0",
                mkstream=True,
            )
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def _record_skipped(self, count: int = 1) -> None:
        """Increment in-memory and Redis skipped-trace counters without raising."""
        self.skipped_count += count
        if hasattr(self._redis, "incrby"):
            try:
                async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                    await self._redis.incrby(SKIPPED_TRACES_KEY, count)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to update skipped trace stat (%s)", type(exc).__name__)

    async def _ack_entries(self, entry_ids: list[str]) -> None:
        """Acknowledge committed or permanently skipped message IDs in Redis."""
        if not entry_ids:
            return
        await self._redis.xack(self.stream_key, self.group_name, *entry_ids)

    async def _insert_single_row(self, row: tuple[Any, ...]) -> bool:
        """Insert one trace row, retrying with null FKs if the team or key was deleted.

        Returns:
            True if the row was stored (or skipped as a duplicate), False if permanently
            unrecoverable and counted as skipped.

        Raises:
            Exception: Re-raises transient DB connection/timeout errors so the caller
                keeps the entry unacknowledged and retries later.
        """
        if self._db_pool is None:
            raise ConnectionError("Database pool is not initialized.")

        try:
            async with db_connection(self._db_pool, self.db_timeout_s) as conn:
                async with conn.transaction():
                    await conn.execute(INSERT_TRACE_SQL, *row)
            return True
        except asyncpg.ForeignKeyViolationError:
            pass
        except Exception as exc:  # noqa: BLE001
            if is_transient_db_error(exc):
                raise
            logger.warning("Skipping unrecoverable trace row (%s)", type(exc).__name__)
            await self._record_skipped(1)
            return False

        # Team or API key was deleted after the request authenticated: try preserving
        # team_id first (only key deleted), then nulling both team_id and key_id.
        orig_team_id, orig_key_id = row[1], row[2]
        fallbacks: list[tuple[int | None, int | None]] = []
        if orig_key_id is not None and orig_team_id is not None:
            fallbacks.append((orig_team_id, None))
        fallbacks.append((None, None))

        for fb_team, fb_key in fallbacks:
            adjusted = _with_nullable_fks(row, team_id=fb_team, key_id=fb_key)
            try:
                async with db_connection(self._db_pool, self.db_timeout_s) as conn:
                    async with conn.transaction():
                        await conn.execute(INSERT_TRACE_SQL, *adjusted)
                return True
            except asyncpg.ForeignKeyViolationError:
                continue
            except Exception as exc:  # noqa: BLE001
                if is_transient_db_error(exc):
                    raise
                logger.warning("Skipping unrecoverable trace row (%s)", type(exc).__name__)
                await self._record_skipped(1)
                return False

        logger.warning("Skipping trace row after FK fallback (ForeignKeyViolationError)")
        await self._record_skipped(1)
        return False

    async def process_entries(
        self,
        entries: list[tuple[str, dict[Any, Any]]],
    ) -> tuple[bool, list[tuple[str, dict[Any, Any]]]]:
        """Persist ``entries`` to Postgres and acknowledge only after commit.

        Returns:
            ``(all_done, remaining_unacked_entries)``. When Postgres is unavailable,
            ``all_done`` is False and ``remaining_unacked_entries`` holds the entries
            that were NOT acknowledged and must be retried after backoff.
        """
        if not entries:
            return True, []

        valid_pairs: list[tuple[str, tuple[Any, ...]]] = []
        malformed_ids: list[str] = []

        for raw_id, fields in entries:
            entry_id = raw_id.decode() if isinstance(raw_id, bytes) else str(raw_id)
            try:
                row_tuple = parse_trace_row(fields)
                valid_pairs.append((entry_id, row_tuple))
            except Exception as exc:  # noqa: BLE001 - poison payload can never be parsed
                logger.warning("Skipping malformed stream entry (%s)", type(exc).__name__)
                await self._record_skipped(1)
                malformed_ids.append(entry_id)

        if malformed_ids:
            await self._ack_entries(malformed_ids)

        if not valid_pairs:
            return True, []

        if self._db_pool is None:
            raw_by_id = {
                (eid.decode() if isinstance(eid, bytes) else str(eid)): f
                for eid, f in entries
            }
            remaining = [(eid, raw_by_id[eid]) for eid, _ in valid_pairs]
            return False, remaining

        # Fast path: single atomic batch transaction.
        try:
            async with db_connection(self._db_pool, self.db_timeout_s) as conn:
                async with conn.transaction():
                    await conn.executemany(
                        INSERT_TRACE_SQL,
                        [row for _, row in valid_pairs],
                    )
            await self._ack_entries([eid for eid, _ in valid_pairs])
            self.inserted_batches += 1
            return True, []
        except Exception as exc:  # noqa: BLE001
            if is_transient_db_error(exc):
                logger.warning(
                    "Postgres unavailable during trace batch (%s); keeping %d unacknowledged",
                    type(exc).__name__,
                    len(valid_pairs),
                )
                raw_by_id = {
                    (eid.decode() if isinstance(eid, bytes) else str(eid)): f
                    for eid, f in entries
                }
                return False, [(eid, raw_by_id[eid]) for eid, _ in valid_pairs]
            logger.warning(
                "Trace batch failed (%s); falling back to row-by-row insert",
                type(exc).__name__,
            )

        # Slow path: isolate bad rows or deleted FKs row by row without losing healthy rows.
        acked_ids: list[str] = []
        raw_by_id = {
            (eid.decode() if isinstance(eid, bytes) else str(eid)): f
            for eid, f in entries
        }
        for idx, (entry_id, row) in enumerate(valid_pairs):
            try:
                await self._insert_single_row(row)
                acked_ids.append(entry_id)
            except Exception as exc:  # noqa: BLE001 - transient DB failure mid-fallback
                logger.warning(
                    "Postgres failed during single-row trace insert (%s); pausing batch",
                    type(exc).__name__,
                )
                if acked_ids:
                    await self._ack_entries(acked_ids)
                remaining_pairs = valid_pairs[idx:]
                return False, [(eid, raw_by_id[eid]) for eid, _ in remaining_pairs]

        if acked_ids:
            await self._ack_entries(acked_ids)
        return True, []

    async def reclaim_abandoned(self) -> bool:
        """Reclaim and persist messages left pending by crashed workers via ``XAUTOCLAIM``.

        Returns True if all reclaimed messages were committed (or none existed), False if
        Postgres failed and ``self._unacked_buffer`` holds entries to retry.
        """
        start_id = "0-0"
        while True:
            try:
                res = await self._redis.xautoclaim(
                    self.stream_key,
                    self.group_name,
                    self.consumer_name,
                    min_idle_time=self.min_idle_ms,
                    start_id=start_id,
                    count=self.batch_size,
                )
            except ResponseError as exc:
                if "NOGROUP" in str(exc):
                    await self.ensure_group()
                    return True
                raise

            next_id = res[0].decode() if isinstance(res[0], bytes) else str(res[0])
            claimed: list[tuple[str, dict[Any, Any]]] = list(res[1] or [])
            if not claimed:
                return True

            ok, remaining = await self.process_entries(claimed)
            if not ok:
                self._unacked_buffer = remaining
                return False

            if next_id in ("0-0", "0") or len(claimed) < self.batch_size:
                return True
            start_id = next_id

    async def drain_own_pending(self) -> bool:
        """Process any messages already pending for this exact consumer name at startup."""
        while True:
            try:
                resp = await self._redis.xreadgroup(
                    self.group_name,
                    self.consumer_name,
                    {self.stream_key: "0"},
                    count=self.batch_size,
                )
            except ResponseError as exc:
                if "NOGROUP" in str(exc):
                    await self.ensure_group()
                    return True
                raise

            entries = self._extract_entries(resp)
            if not entries:
                return True
            ok, remaining = await self.process_entries(entries)
            if not ok:
                self._unacked_buffer = remaining
                return False

    @staticmethod
    def _extract_entries(resp: Any) -> list[tuple[str, dict[Any, Any]]]:
        """Unpack ``xreadgroup``'s ``[[stream_name, [(id, fields), ...]]]`` response."""
        if not resp:
            return []
        out: list[tuple[str, dict[Any, Any]]] = []
        for _stream_name, stream_entries in resp:
            for entry_id, fields in stream_entries:
                eid = entry_id.decode() if isinstance(entry_id, bytes) else str(entry_id)
                out.append((eid, fields))
        return out

    async def step(self) -> bool:
        """Run one poll/retry iteration. Returns True if clean, False if backing off."""
        if self._unacked_buffer:
            ok, remaining = await self.process_entries(self._unacked_buffer)
            self._unacked_buffer = remaining
            return ok

        try:
            resp = await self._redis.xreadgroup(
                self.group_name,
                self.consumer_name,
                {self.stream_key: ">"},
                count=self.batch_size,
                block=self.block_ms,
            )
        except ResponseError as exc:
            if "NOGROUP" in str(exc):
                await self.ensure_group()
                return True
            raise

        entries = self._extract_entries(resp)
        if not entries:
            # Zero Postgres queries when idle so Neon can sleep.
            return True

        ok, remaining = await self.process_entries(entries)
        self._unacked_buffer = remaining
        return ok

    async def run(self, stop_event: asyncio.Event) -> None:
        """Run the consumer loop until ``stop_event`` is set, finishing any active batch."""
        backoff_s = INITIAL_BACKOFF_S
        last_reclaim = 0.0

        while not stop_event.is_set():
            try:
                await self.ensure_group()
                await self.drain_own_pending()
                await self.reclaim_abandoned()
                last_reclaim = time.monotonic()
                break
            except Exception as exc:  # noqa: BLE001
                logger.warning("Worker startup check failed (%s); retrying", type(exc).__name__)
                await self._wait_or_stop(stop_event, backoff_s)
                backoff_s = min(MAX_BACKOFF_S, backoff_s * 2.0)

        backoff_s = INITIAL_BACKOFF_S
        while not stop_event.is_set():
            try:
                now = time.monotonic()
                if not self._unacked_buffer and (now - last_reclaim) >= self.reclaim_interval_s:
                    reclaimed_ok = await self.reclaim_abandoned()
                    last_reclaim = now
                    if not reclaimed_ok:
                        await self._wait_or_stop(stop_event, backoff_s)
                        backoff_s = min(MAX_BACKOFF_S, backoff_s * 2.0)
                        continue

                ok = await self.step()
                if ok:
                    backoff_s = INITIAL_BACKOFF_S
                else:
                    await self._wait_or_stop(stop_event, backoff_s)
                    backoff_s = min(MAX_BACKOFF_S, backoff_s * 2.0)
            except Exception as exc:  # noqa: BLE001 - survive Redis blips without exiting
                logger.warning("Worker loop error (%s); backing off", type(exc).__name__)
                await self._wait_or_stop(stop_event, backoff_s)
                backoff_s = min(MAX_BACKOFF_S, backoff_s * 2.0)

    async def _wait_or_stop(self, stop_event: asyncio.Event, delay_s: float) -> None:
        """Sleep for ``delay_s`` or wake early when ``stop_event`` is signalled."""
        try:
            async with asyncio.timeout(delay_s):
                await stop_event.wait()
        except TimeoutError:
            pass
