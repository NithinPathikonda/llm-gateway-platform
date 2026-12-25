"""Admin pages for evals: datasets, starting a run, and the report comparing its results.

Starting a run saves it in Postgres and puts its ID on a Redis stream. The worker does the
slow part, so the page answers at once.
"""

from __future__ import annotations

import json
from typing import Annotated, Any

import asyncpg
from fastapi import APIRouter, Depends, Request, Response

from control.auth import AdminSession
from control.pages import (
    MAX_PG_INT32,
    Form,
    PageError,
    go_to,
    page_connection,
    render,
    signed_form,
    signed_in,
    try_redis,
    valid_id,
)
from shared.evals import (
    ACTIVE_STATUSES,
    EVAL_JOBS_STREAM,
    EVAL_STREAM_MAXLEN,
    RESUMABLE_STATUSES,
)
from shared.models import ModelConfig, get_model_registry

router = APIRouter(prefix="/admin", tags=["admin"])

Session = Annotated[AdminSession, Depends(signed_in)]
SignedForm = Annotated[tuple[AdminSession, Form], Depends(signed_form)]

MAX_ITEMS = 100
MAX_DATASETS = 100
MAX_ANSWERS_PER_RUN = 200
MAX_RUNS_PER_DAY = 10  # Free models have a small daily limit, shared with real traffic.

REPORT_SQL = """
SELECT
    version,
    model,
    COUNT(*)::int AS answered,
    COUNT(*) FILTER (WHERE correct)::int AS correct,
    percentile_cont(0.50) WITHIN GROUP (ORDER BY latency_ms) AS p50_latency_ms,
    SUM(tokens)::bigint AS tokens,
    SUM(cost_micro_inr)::bigint AS cost_micro_inr
FROM eval_results
WHERE run_id = $1
GROUP BY version, model
ORDER BY model, version
"""


def usable_models(request: Request) -> list[ModelConfig]:
    """Return the models whose provider has a key."""
    configured = set(request.app.state.settings.configured_providers())
    return [m for m in get_model_registry().models if m.provider in configured]


# --- Datasets -----------------------------------------------------------------------------


@router.get("/datasets")
async def list_datasets(request: Request, session: Session) -> Response:
    """Show every dataset and the form for a new one."""
    async with page_connection(request) as conn:
        datasets = await conn.fetch(
            """
            SELECT d.id, d.name, d.description, COUNT(i.id) AS items
            FROM datasets d LEFT JOIN dataset_items i ON i.dataset_id = d.id
            GROUP BY d.id ORDER BY d.name
            """
        )
    return render(request, "datasets.html", session, active_nav="evals", datasets=datasets)


@router.post("/datasets")
async def create_dataset(request: Request, signed: SignedForm) -> Response:
    """Save a dataset from lines of JSON. All lines are saved, or none."""
    _, form = signed
    name = form.text("name", label="Name", max_chars=80)
    description = form.text("description", max_chars=300)
    items = parse_items(form.text("items", label="Items", max_chars=200_000))
    try:
        async with page_connection(request) as conn, conn.transaction():
            if await conn.fetchval("SELECT COUNT(*) FROM datasets") >= MAX_DATASETS:
                raise PageError("There are too many datasets.")
            dataset_id = await conn.fetchval(
                "INSERT INTO datasets (name, description) VALUES ($1, $2) RETURNING id",
                name,
                description,
            )
            await conn.executemany(
                "INSERT INTO dataset_items (dataset_id, input, expected) VALUES ($1, $2::jsonb, $3)",
                [(dataset_id, json.dumps(values), expected) for values, expected in items],
            )
    except asyncpg.UniqueViolationError as exc:
        raise PageError(f"A dataset called {name} already exists.") from exc
    return go_to(f"/admin/datasets/{dataset_id}")


@router.get("/datasets/{dataset_id}")
async def show_dataset(request: Request, dataset_id: int, session: Session) -> Response:
    """Show a dataset's questions and expected answers."""
    async with page_connection(request) as conn:
        dataset = await conn.fetchrow(
            "SELECT id, name, description FROM datasets WHERE id = $1", valid_id(dataset_id)
        )
        if dataset is None:
            raise PageError("There is no such dataset.", status_code=404)
        rows = await conn.fetch(
            "SELECT input, expected FROM dataset_items WHERE dataset_id = $1 ORDER BY id",
            dataset_id,
        )
    items = [{"values": _load(row["input"]), "expected": row["expected"]} for row in rows]
    return render(
        request, "dataset_detail.html", session, active_nav="evals", dataset=dataset, items=items
    )


def parse_items(text: str) -> list[tuple[dict[str, str], str]]:
    """Read one item per line: ``{"input": {"message": "..."}, "expected": "refund"}``.

    Raises:
        PageError: Naming the first line that is wrong.
    """
    items: list[tuple[dict[str, str], str]] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
            values, expected = item["input"], item["expected"]
            valid = (
                isinstance(values, dict)
                and bool(values)
                and all(isinstance(value, str) for value in values.values())
                and isinstance(expected, str)
                and bool(expected.strip())
                and "\\u0000" not in line
            )
        except (ValueError, KeyError, TypeError, RecursionError):
            valid = False
        if not valid:
            raise PageError(
                f'Line {number} is not valid. Use: {{"input": {{"message": "..."}}, '
                '"expected": "..."}'
            )
        items.append((values, expected.strip()))
    if not 1 <= len(items) <= MAX_ITEMS:
        raise PageError(f"A dataset needs 1 to {MAX_ITEMS} items.")
    return items


# --- Runs ---------------------------------------------------------------------------------


@router.get("/evals")
async def list_runs(request: Request, session: Session) -> Response:
    """Show recent runs and the form for a new one."""
    async with page_connection(request) as conn:
        runs = await conn.fetch(
            """
            SELECT r.id, r.status, r.versions, r.models, r.created_at, p.name AS prompt,
                   d.name AS dataset
            FROM eval_runs r
            JOIN prompts p ON p.id = r.prompt_id
            JOIN datasets d ON d.id = r.dataset_id
            ORDER BY r.id DESC LIMIT 50
            """
        )
        prompts = await conn.fetch(
            """
            SELECT p.name, MAX(v.version) AS newest
            FROM prompts p JOIN prompt_versions v ON v.prompt_id = p.id
            GROUP BY p.id ORDER BY p.name
            """
        )
        datasets = await conn.fetch("SELECT id, name FROM datasets ORDER BY name")
    return render(
        request,
        "evals.html",
        session,
        active_nav="evals",
        runs=runs,
        prompts=prompts,
        datasets=datasets,
        models=usable_models(request),
    )


@router.post("/evals")
async def start_run(request: Request, signed: SignedForm) -> Response:
    """Check the choices, save the run and hand it to the worker."""
    _, form = signed
    prompt_name = form.text("prompt", label="Prompt", max_chars=64)
    dataset_id = form.whole_number("dataset_id", label="Dataset", low=1, high=MAX_PG_INT32)
    versions = parse_versions(form.text("versions", label="Versions", max_chars=60))
    models = form.values("models")
    if not models or not set(models) <= {model.id for model in usable_models(request)}:
        raise PageError("Choose at least one available model.")

    try:
        async with page_connection(request) as conn, conn.transaction():
            prompt_id = await conn.fetchval("SELECT id FROM prompts WHERE name = $1", prompt_name)
            saved = await conn.fetch(
                """
                SELECT version, variables FROM prompt_versions
                WHERE prompt_id = $1 AND version = ANY($2::int[])
                """,
                prompt_id,
                versions,
            )
            if len(saved) != len(versions):
                raise PageError("One of those versions does not exist.")
            rows = await conn.fetch("SELECT input FROM dataset_items WHERE dataset_id = $1", dataset_id)
            _check_fits(rows, saved, len(versions) * len(models))
            started_today = await conn.fetchval(
                "SELECT COUNT(*) FROM eval_runs WHERE created_at > NOW() - INTERVAL '1 day'"
            )
            if started_today >= MAX_RUNS_PER_DAY:
                raise PageError(f"Only {MAX_RUNS_PER_DAY} runs a day are allowed.")
            run_id = await conn.fetchval(
                """
                INSERT INTO eval_runs (prompt_id, dataset_id, versions, models)
                VALUES ($1, $2, $3, $4) RETURNING id
                """,
                prompt_id,
                dataset_id,
                versions,
                models,
            )
    except asyncpg.UniqueViolationError as exc:
        raise PageError("Another run is still going. Wait for it, or cancel it.") from exc
    await _send_to_worker(request, run_id)
    return go_to(f"/admin/evals/{run_id}")


@router.get("/evals/{run_id}")
async def show_run(request: Request, run_id: int, session: Session) -> Response:
    """Show accuracy, speed and cost for each version and model, and the wrong answers."""
    async with page_connection(request) as conn:
        run = await conn.fetchrow(
            """
            SELECT r.*, p.name AS prompt, p.live_version, d.name AS dataset,
                   (SELECT COUNT(*) FROM dataset_items i WHERE i.dataset_id = d.id)::int AS items
            FROM eval_runs r
            JOIN prompts p ON p.id = r.prompt_id
            JOIN datasets d ON d.id = r.dataset_id
            WHERE r.id = $1
            """,
            valid_id(run_id),
        )
        if run is None:
            raise PageError("There is no such run.", status_code=404)
        rows = await conn.fetch(REPORT_SQL, run_id)
        wrong = await conn.fetch(
            """
            SELECT e.version, e.model, i.input, i.expected, e.output
            FROM eval_results e JOIN dataset_items i ON i.id = e.item_id
            WHERE e.run_id = $1 AND NOT e.correct
            ORDER BY e.model, e.version, i.id
            """,
            run_id,
        )
    report = [{**dict(row), "accuracy": row["correct"] / row["answered"]} for row in rows]
    return render(
        request,
        "eval_detail.html",
        session,
        active_nav="evals",
        run=run,
        report=report,
        best=best_version(report, run["items"]),
        answered=sum(row["answered"] for row in report),
        total=run["items"] * len(run["versions"]) * len(run["models"]),
        wrong=[{**dict(row), "values": _load(row["input"])} for row in wrong],
        is_active=run["status"] in ACTIVE_STATUSES,
        can_resume=run["status"] in RESUMABLE_STATUSES,
    )


@router.post("/evals/{run_id}/cancel")
async def cancel_run(request: Request, run_id: int, signed: SignedForm) -> Response:
    """Stop a run. The worker notices before its next question."""
    async with page_connection(request) as conn:
        await conn.execute(
            """
            UPDATE eval_runs SET status = 'cancelled', finished_at = NOW()
            WHERE id = $1 AND status IN ('queued', 'running')
            """,
            valid_id(run_id),
        )
    return go_to(f"/admin/evals/{run_id}")


@router.post("/evals/{run_id}/resume")
async def resume_run(request: Request, run_id: int, signed: SignedForm) -> Response:
    """Continue a stopped run. Answers that were already saved are kept."""
    try:
        async with page_connection(request) as conn:
            resumed = await conn.fetchval(
                """
                UPDATE eval_runs SET status = 'queued', error = NULL, finished_at = NULL
                WHERE id = $1 AND status = ANY($2::text[]) RETURNING id
                """,
                valid_id(run_id),
                list(RESUMABLE_STATUSES),
            )
    except asyncpg.UniqueViolationError as exc:
        raise PageError("Another run is still going. Wait for it, or cancel it.") from exc
    if resumed is None:
        raise PageError("This run cannot be resumed.")
    await _send_to_worker(request, run_id)
    return go_to(f"/admin/evals/{run_id}")


async def _send_to_worker(request: Request, run_id: int) -> None:
    """Put the run on the stream. If that fails, mark it failed so it can be resumed."""
    sent = await try_redis(
        request,
        lambda redis: redis.xadd(
            EVAL_JOBS_STREAM, {"run_id": str(run_id)}, maxlen=EVAL_STREAM_MAXLEN, approximate=True
        ),
    )
    if sent:
        return
    async with page_connection(request) as conn:
        await conn.execute(
            """
            UPDATE eval_runs SET status = 'failed', error = $2, finished_at = NOW()
            WHERE id = $1 AND status = 'queued'
            """,
            run_id,
            "Redis was unavailable, so the worker never received this run.",
        )


def _check_fits(rows: list[Any], versions: list[Any], combinations: int) -> None:
    """Refuse a run whose data does not fill the prompt, or that is too large."""
    if not rows:
        raise PageError("That dataset has no items.")
    if len(rows) * combinations > MAX_ANSWERS_PER_RUN:
        raise PageError(
            f"That needs {len(rows) * combinations} answers. The maximum is {MAX_ANSWERS_PER_RUN}."
        )
    needed = {variable for version in versions for variable in version["variables"]}
    if any(not needed <= _load(row["input"]).keys() for row in rows):
        raise PageError(f"Every dataset item needs these variables: {', '.join(sorted(needed))}.")


def parse_versions(text: str) -> list[int]:
    """Read version numbers from text such as ``1, 2``."""
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts or any(not p.isascii() or not p.isdigit() or len(p) > 9 for p in parts):
        raise PageError("Write the versions as numbers, for example: 1, 2")
    return sorted({int(part) for part in parts})


def best_version(report: list[dict[str, Any]], items: int) -> dict[str, Any] | None:
    """Return the most accurate result, or the cheaper one if two are equally accurate.

    Results with missing answers are ignored, because they were tested on fewer questions.
    """
    complete = [row for row in report if row["answered"] == items]
    return max(complete, key=lambda row: (row["accuracy"], -row["cost_micro_inr"]), default=None)



def _load(raw: Any) -> dict[str, Any]:
    """Return a JSONB column as a dictionary. asyncpg returns it as text."""
    return json.loads(raw) if isinstance(raw, str) else dict(raw)
