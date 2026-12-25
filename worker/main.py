"""Entry point for the background worker process: saves traces and runs evals.

Creates the Postgres pool with exponential retry backoff so the worker survives starting
before the database is reachable, handles ``SIGTERM`` / ``SIGINT`` gracefully by finishing
the current batch before exiting, and never polls Postgres when the Redis stream is idle.

Usage:
    uv run python -m worker.main
"""

from __future__ import annotations

import asyncio
import logging
import signal
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from shared.config import Settings, get_settings
from shared.db import create_db_pool
from shared.models import get_model_registry
from shared.pii import install_pii_logging_filter
from shared.redis import create_redis_client
from worker.evals import EvalWorker
from worker.traces import TraceWorker

logger = logging.getLogger(__name__)

INITIAL_POOL_BACKOFF_S = 0.5
MAX_POOL_BACKOFF_S = 10.0


async def create_pool_with_retries(
    settings: Settings,
    stop_event: asyncio.Event,
    *,
    pool_factory: Callable[[Settings], Awaitable[Any]] = create_db_pool,
) -> Any | None:
    """Create the Postgres connection pool, retrying with growing delays until ready.

    Returns ``None`` only if ``stop_event`` is set before Postgres becomes reachable.
    """
    delay_s = INITIAL_POOL_BACKOFF_S
    while not stop_event.is_set():
        try:
            pool = await pool_factory(settings)
            return pool
        except Exception as exc:  # noqa: BLE001 - never log DSN or credentials
            logger.warning(
                "Worker Postgres pool init failed (%s); retrying in %.1fs",
                type(exc).__name__,
                delay_s,
            )
            try:
                async with asyncio.timeout(delay_s):
                    await stop_event.wait()
            except TimeoutError:
                pass
            delay_s = min(MAX_POOL_BACKOFF_S, delay_s * 2.0)
    return None


async def run_worker(settings: Settings | None = None) -> None:
    """Initialize Redis and Postgres clients, install signal handlers, and run the worker."""
    install_pii_logging_filter()
    cfg = settings or get_settings()
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    redis_client = create_redis_client(cfg)
    db_pool = None
    try:
        db_pool = await create_pool_with_retries(cfg, stop_event)
        if db_pool is None:
            return
        worker = TraceWorker(redis_client=redis_client, db_pool=db_pool)
        logger.info("Worker started (consumer=%s)", worker.consumer_name)
        async with httpx.AsyncClient() as http_client:
            eval_worker = EvalWorker(
                redis_client=redis_client,
                db_pool=db_pool,
                http_client=http_client,
                gateway_url=cfg.gateway_url,
                registry=get_model_registry(),
                usd_inr=cfg.usd_inr,
            )
            # Separate tasks, so a long eval run never delays the traces.
            await asyncio.gather(worker.run(stop_event), eval_worker.run(stop_event))
        logger.info("Worker shutting down cleanly")
    finally:
        if db_pool is not None:
            await db_pool.close()
        await redis_client.aclose()


def main() -> None:
    """CLI entry point for ``python -m worker.main``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
