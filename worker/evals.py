"""Carries out eval runs: every prompt version, on every model, for every dataset item.

``control/`` saves a run in Postgres and puts its ID on the Redis stream ``eval_jobs``. This
worker sends each question through our own gateway, so evals use the same code as customers.

How results stay correct:
- The run uses a temporary key pinned to one model. The gateway never falls back for it, so
  no answer is reported under the wrong model.
- Each answer is saved at once and only once. A run that stops halfway continues from the
  missing answers.
- An answer that could not be obtained is left out and reported, not counted as wrong.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import secrets
import socket
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from redis.exceptions import ResponseError

from shared.db import db_connection
from shared.evals import EVAL_JOBS_STREAM
from shared.models import ModelConfig, ModelRegistry
from shared.pricing import calculate_cost_micro_inr
from shared.security import hash_api_key

logger = logging.getLogger(__name__)

EVAL_GROUP_NAME = "eval_workers"
EVAL_TEAM_NAME = "platform-evals"
EVAL_TEAM_BUDGET_MICRO_INR = 100_000_000
EVAL_KEY_RPM = 600

# Must stay below the 3 second Redis socket timeout.
READ_BLOCK_MS = 1000
RECLAIM_INTERVAL_S = 60.0
# Longer than one call can take, so a run that is still working is never taken over.
MIN_IDLE_MS = 180_000
DB_TIMEOUT_S = 5.0
HTTP_TIMEOUT_S = 100.0

MAX_TRIES_PER_ANSWER = 3
RETRY_WAIT_S = 20.0
MAX_RUN_TRIES = 3
RUN_RETRY_WAIT_S = 5.0
MAX_ANSWER_TOKENS = 300
MAX_SAVED_OUTPUT_CHARS = 2_000


class EvalConfigError(Exception):
    """The run can never succeed as configured, such as an unknown model."""


@dataclass(frozen=True)
class EvalRun:
    """What one run has to do."""

    id: int
    prompt_name: str
    versions: list[int]
    models: list[ModelConfig]
    items: list[tuple[int, dict[str, Any], str]]
    done: set[tuple[int, int, str]]

    @property
    def total(self) -> int:
        """Return how many answers a complete run has."""
        return len(self.versions) * len(self.models) * len(self.items)


@dataclass(frozen=True)
class EvalAnswer:
    """One model answer with what it cost."""

    output: str
    latency_ms: int
    tokens: int
    cost_micro_inr: int


def normalize_label(text: str) -> str:
    """Prepare a label for an exact comparison: ``' "Refund."\\n'`` -> ``refund``.

    Only spaces, quotes, asterisks, full stops and letter case are ignored. A sentence that
    merely contains the right word is still wrong.
    """
    return text.strip().strip("\"'`*. \n").casefold()


class EvalWorker:
    """Reads run IDs from Redis and completes them one at a time."""

    def __init__(
        self,
        *,
        redis_client: Any,
        db_pool: Any,
        http_client: httpx.AsyncClient,
        gateway_url: str,
        registry: ModelRegistry,
        usd_inr: int,
        sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    ) -> None:
        """Store the connections. ``sleep_fn`` lets tests skip the waiting."""
        self._redis = redis_client
        self._db_pool = db_pool
        self._http = http_client
        self._url = f"{gateway_url.rstrip('/')}/v1/chat/completions"
        self._registry = registry
        self._usd_inr = usd_inr
        self._sleep = sleep_fn
        self._consumer = f"evals-{socket.gethostname()}-{os.getpid()}"

    # --- Reading jobs -----------------------------------------------------------------

    async def ensure_group(self) -> None:
        """Create the consumer group if it does not exist yet."""
        try:
            await self._redis.xgroup_create(
                EVAL_JOBS_STREAM, EVAL_GROUP_NAME, id="0", mkstream=True
            )
        except ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def run(self, stop_event: asyncio.Event) -> None:
        """Process jobs until ``stop_event`` is set. Postgres is not used while idle."""
        next_reclaim = 0.0
        while not stop_event.is_set():
            try:
                if time.monotonic() >= next_reclaim:
                    await self.ensure_group()
                    await self._take_over_abandoned(stop_event)
                    next_reclaim = time.monotonic() + RECLAIM_INTERVAL_S
                response = await self._redis.xreadgroup(
                    EVAL_GROUP_NAME,
                    self._consumer,
                    {EVAL_JOBS_STREAM: ">"},
                    count=1,
                    block=READ_BLOCK_MS,
                )
                for _stream, entries in response or []:
                    await self._handle_entries(entries, stop_event)
            except Exception as exc:  # noqa: BLE001 - keep running through Redis outages
                logger.warning("Eval worker error (%s); trying again", type(exc).__name__)
                next_reclaim = 0.0
                await self._wait_or_stop(stop_event, RUN_RETRY_WAIT_S)

    async def _take_over_abandoned(self, stop_event: asyncio.Event) -> None:
        """Continue jobs whose worker stopped without finishing them."""
        claimed = await self._redis.xautoclaim(
            EVAL_JOBS_STREAM,
            EVAL_GROUP_NAME,
            self._consumer,
            min_idle_time=MIN_IDLE_MS,
            count=1,
        )
        await self._handle_entries(claimed[1], stop_event)

    async def _handle_entries(self, entries: list[Any], stop_event: asyncio.Event) -> None:
        """Process each job, then acknowledge it unless we are shutting down."""
        for entry_id, fields in entries:
            try:
                run_id = int((fields or {})["run_id"])
            except (KeyError, ValueError, TypeError):
                logger.warning("Skipping an eval job without a valid run ID")
            else:
                if not await self._process_with_retries(run_id, entry_id, stop_event):
                    return
            await self._redis.xack(EVAL_JOBS_STREAM, EVAL_GROUP_NAME, entry_id)

    async def _process_with_retries(
        self, run_id: int, entry_id: str, stop_event: asyncio.Event
    ) -> bool:
        """Work on a run, trying again after a temporary failure.

        Returns False if the worker is stopping, so another worker continues the run later.
        """
        for attempt in range(1, MAX_RUN_TRIES + 1):
            try:
                await self.process_run(run_id, entry_id=entry_id, stop_event=stop_event)
                return not stop_event.is_set()
            except EvalConfigError as exc:
                await self._finish(run_id, "failed", str(exc))
                return True
            except Exception as exc:  # noqa: BLE001 - usually a short database outage
                logger.warning("Eval run stopped (%s), try %d", type(exc).__name__, attempt)
                error_name = type(exc).__name__
            await self._wait_or_stop(stop_event, RUN_RETRY_WAIT_S)
            if stop_event.is_set():
                return False
        await self._finish(run_id, "failed", f"The run stopped after an error ({error_name}).")
        return True

    async def _heartbeat(self, entry_id: str | None) -> None:
        """Show that this job is still being worked on, so no other worker takes it."""
        if entry_id is not None:
            await self._redis.xclaim(
                EVAL_JOBS_STREAM,
                EVAL_GROUP_NAME,
                self._consumer,
                min_idle_time=0,
                message_ids=[entry_id],
                justid=True,
            )

    # --- One run ----------------------------------------------------------------------

    async def process_run(
        self, run_id: int, *, entry_id: str | None = None, stop_event: asyncio.Event
    ) -> None:
        """Get every missing answer of a run and save its final status.

        Each model has its own lane with pauses that fit its free limit, so a slow model
        does not hold up the other one.
        """
        run = await self._start(run_id)
        if run is None:
            return
        raw_key, key_id = await self._create_key()
        try:
            async with asyncio.TaskGroup() as lanes:
                for model in run.models:
                    lanes.create_task(self._run_lane(run, model, raw_key, entry_id, stop_event))
        except ExceptionGroup as group:
            # A lane's real error decides whether the run is tried again.
            raise group.exceptions[0] from group
        finally:
            await self._revoke_key(key_id)
        if stop_event.is_set():
            return
        async with db_connection(self._db_pool, DB_TIMEOUT_S) as conn:
            saved = await conn.fetchval(
                "SELECT COUNT(*) FROM eval_results WHERE run_id = $1", run_id
            )
        if saved >= run.total:
            await self._finish(run_id, "completed", None)
        else:
            missing = run.total - saved
            await self._finish(
                run_id, "partial", f"{missing} of {run.total} answers are missing."
            )

    async def _start(self, run_id: int) -> EvalRun | None:
        """Mark the run as running and load its work. Return None if nothing is to be done."""
        async with db_connection(self._db_pool, DB_TIMEOUT_S) as conn:
            row = await conn.fetchrow(
                """
                UPDATE eval_runs r
                SET status = 'running', error = NULL, started_at = COALESCE(started_at, NOW())
                FROM prompts p
                WHERE r.id = $1 AND p.id = r.prompt_id AND r.status IN ('queued', 'running')
                RETURNING r.versions, r.models, r.dataset_id, p.name
                """,
                run_id,
            )
            if row is None:
                return None
            items = await conn.fetch(
                "SELECT id, input, expected FROM dataset_items WHERE dataset_id = $1 ORDER BY id",
                row["dataset_id"],
            )
            done = await conn.fetch(
                "SELECT item_id, version, model FROM eval_results WHERE run_id = $1", run_id
            )
        models = [self._registry.get_model(model_id) for model_id in row["models"]]
        if not items or None in models:
            raise EvalConfigError("The dataset is empty or a model is no longer available.")
        return EvalRun(
            id=run_id,
            prompt_name=row["name"],
            versions=list(row["versions"]),
            models=[model for model in models if model is not None],
            items=[(r["id"], _as_dict(r["input"]), r["expected"]) for r in items],
            done={(r["item_id"], r["version"], r["model"]) for r in done},
        )

    async def _run_lane(
        self,
        run: EvalRun,
        model: ModelConfig,
        raw_key: str,
        entry_id: str | None,
        stop_event: asyncio.Event,
    ) -> None:
        """Ask one model every question for every version, one call at a time."""
        spacing_s = self._registry.providers[model.provider].eval_spacing_s
        for item_id, variables, expected in run.items:
            for version in run.versions:
                if (item_id, version, model.id) in run.done:
                    continue
                if stop_event.is_set() or not await self._still_running(run.id):
                    return
                started = time.monotonic()
                answer = await self._ask(run, model, version, variables, raw_key, entry_id)
                if answer is not None:
                    await self._save(run.id, item_id, version, model.id, answer, expected)
                await self._sleep(max(0.0, spacing_s - (time.monotonic() - started)))

    async def _ask(
        self,
        run: EvalRun,
        model: ModelConfig,
        version: int,
        variables: dict[str, Any],
        raw_key: str,
        entry_id: str | None,
    ) -> EvalAnswer | None:
        """Send one question through the gateway. Return None if it stays unavailable.

        Raises:
            EvalConfigError: If the gateway says the request itself is wrong.
        """
        for attempt in range(MAX_TRIES_PER_ANSWER):
            if attempt:
                await self._sleep(RETRY_WAIT_S)
            await self._heartbeat(entry_id)
            started = time.perf_counter()
            try:
                response = await self._http.post(
                    self._url,
                    headers={
                        "Authorization": f"Bearer {raw_key}",
                        "X-Tomato-Cache": "bypass",
                        "X-Tomato-Trace-Group": f"eval-run-{run.id}",
                    },
                    json={
                        "model": model.id,
                        "prompt": {
                            "name": run.prompt_name,
                            "version": version,
                            "variables": variables,
                        },
                        "temperature": 0,
                        "max_tokens": MAX_ANSWER_TOKENS,
                    },
                    timeout=HTTP_TIMEOUT_S,
                )
            except httpx.HTTPError as exc:
                logger.warning("Eval call failed (%s)", type(exc).__name__)
                continue
            if response.status_code == 200:
                latency_ms = int((time.perf_counter() - started) * 1000)
                return self._read_answer(response, model, latency_ms)
            if response.status_code in (400, 401, 404, 422):
                raise EvalConfigError(f"The gateway refused a request: {_error_code(response)}.")
        return None

    def _read_answer(
        self, response: httpx.Response, model: ModelConfig, latency_ms: int
    ) -> EvalAnswer:
        """Turn a successful response into an answer, checking which model wrote it."""
        if response.headers.get("X-Tomato-Model") != model.id:
            raise EvalConfigError("Another model answered, so the result cannot be used.")
        body = response.json()
        usage = body.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens") or 0)
        output_tokens = int(usage.get("completion_tokens") or 0)
        text = str(body["choices"][0]["message"].get("content") or "").replace("\x00", "")
        return EvalAnswer(
            output=text[:MAX_SAVED_OUTPUT_CHARS],
            latency_ms=latency_ms,
            tokens=input_tokens + output_tokens,
            cost_micro_inr=calculate_cost_micro_inr(
                input_tokens, output_tokens, model, self._usd_inr
            ),
        )

    # --- Postgres ---------------------------------------------------------------------

    async def _still_running(self, run_id: int) -> bool:
        """Return False once someone has cancelled the run."""
        async with db_connection(self._db_pool, DB_TIMEOUT_S) as conn:
            status = await conn.fetchval("SELECT status FROM eval_runs WHERE id = $1", run_id)
        return status == "running"

    async def _save(
        self,
        run_id: int,
        item_id: int,
        version: int,
        model_id: str,
        answer: EvalAnswer,
        expected: str,
    ) -> None:
        """Save one answer. A second copy of the same answer is ignored."""
        async with db_connection(self._db_pool, DB_TIMEOUT_S) as conn:
            await conn.execute(
                """
                INSERT INTO eval_results
                    (run_id, item_id, version, model, output, correct, latency_ms, tokens,
                     cost_micro_inr)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                ON CONFLICT (run_id, item_id, version, model) DO NOTHING
                """,
                run_id,
                item_id,
                version,
                model_id,
                answer.output,
                normalize_label(answer.output) == normalize_label(expected),
                answer.latency_ms,
                answer.tokens,
                answer.cost_micro_inr,
            )

    async def _finish(self, run_id: int, status: str, error: str | None) -> None:
        """Save the final status, unless the run was cancelled in the meantime."""
        try:
            async with db_connection(self._db_pool, DB_TIMEOUT_S) as conn:
                await conn.execute(
                    """
                    UPDATE eval_runs SET status = $2, error = $3, finished_at = NOW()
                    WHERE id = $1 AND status IN ('queued', 'running')
                    """,
                    run_id,
                    status,
                    error,
                )
        except Exception as exc:  # noqa: BLE001 - the page offers cancel and resume
            logger.warning("Could not save the eval status (%s)", type(exc).__name__)

    async def _create_key(self) -> tuple[str, int]:
        """Create a temporary pinned key for this run. The raw key is never stored."""
        raw_key = f"tom_run_{secrets.token_urlsafe(24)}"
        async with db_connection(self._db_pool, DB_TIMEOUT_S) as conn:
            async with conn.transaction():
                team_id = await conn.fetchval(
                    """
                    INSERT INTO teams (name, budget_micro_inr, cache_enabled, created_by)
                    VALUES ($1, $2, FALSE, 'system')
                    ON CONFLICT (name) DO UPDATE SET budget_micro_inr = teams.budget_micro_inr
                    RETURNING id
                    """,
                    EVAL_TEAM_NAME,
                    EVAL_TEAM_BUDGET_MICRO_INR,
                )
                key_id = await conn.fetchval(
                    """
                    INSERT INTO api_keys (team_id, key_hash, prefix, rpm, pin_model)
                    VALUES ($1, $2, $3, $4, TRUE)
                    RETURNING id
                    """,
                    team_id,
                    hash_api_key(raw_key),
                    raw_key[:12],
                    EVAL_KEY_RPM,
                )
        return raw_key, key_id

    async def _revoke_key(self, key_id: int) -> None:
        """Switch off the temporary key. Only this process ever knew it."""
        try:
            async with db_connection(self._db_pool, DB_TIMEOUT_S) as conn:
                await conn.execute(
                    "UPDATE api_keys SET revoked_at = NOW() WHERE id = $1", key_id
                )
        except Exception as exc:  # noqa: BLE001 - must not hide the run's own error
            logger.warning("Could not revoke the eval key (%s)", type(exc).__name__)

    async def _wait_or_stop(self, stop_event: asyncio.Event, delay_s: float) -> None:
        """Wait, but return at once when the worker is told to stop."""
        waiter = asyncio.ensure_future(self._sleep(delay_s))
        stopper = asyncio.create_task(stop_event.wait())
        _, pending = await asyncio.wait({waiter, stopper}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()


def _as_dict(raw: Any) -> dict[str, Any]:
    """Return a JSONB column as a dictionary. asyncpg returns it as text."""
    value = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(value, dict):
        raise EvalConfigError("A dataset item is not a JSON object.")
    return value


def _error_code(response: httpx.Response) -> str:
    """Return the gateway's error code, which is safe to show, or the HTTP status."""
    try:
        return str(response.json()["error"]["code"])[:64]
    except (ValueError, KeyError, TypeError):
        return f"HTTP {response.status_code}"
