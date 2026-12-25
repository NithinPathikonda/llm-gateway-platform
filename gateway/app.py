"""FastAPI application for the Tomato AI Platform gateway (Milestone 0: /healthz)."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from shared.config import Settings, get_settings
from shared.db import check_db_health, create_db_pool
from shared.redis import check_redis_health, create_redis_client

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    db_pool: Any = None,
    redis_client: Any = None,
) -> FastAPI:
    """Create the gateway FastAPI app.

    Accepting optional db_pool and redis_client allows unit tests to inject
    fakes without touching real Postgres or Redis instances.
    """
    cfg = settings or get_settings()
    owns_db = db_pool is None
    owns_redis = redis_client is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.settings = cfg
        app.state.db_pool = db_pool
        app.state.redis = redis_client

        if owns_db:
            try:
                app.state.db_pool = await create_db_pool(cfg)
            except Exception as exc:  # noqa: BLE001 - never log DSN/credentials
                logger.warning("Postgres pool init failed on startup: %s", type(exc).__name__)
                app.state.db_pool = None

        if owns_redis:
            try:
                app.state.redis = create_redis_client(cfg)
            except Exception as exc:  # noqa: BLE001 - never log Redis URL/password
                logger.warning("Redis client init failed on startup: %s", type(exc).__name__)
                app.state.redis = None

        try:
            yield
        finally:
            if owns_db and app.state.db_pool is not None:
                await app.state.db_pool.close()
            if owns_redis and app.state.redis is not None:
                await app.state.redis.aclose()

    app = FastAPI(
        title="Tomato AI Platform Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        # Lazily attempt pool creation if Postgres was unreachable at boot (e.g. Neon cold start).
        if owns_db and app.state.db_pool is None:
            try:
                app.state.db_pool = await create_db_pool(cfg)
            except Exception:  # noqa: BLE001
                app.state.db_pool = None

        (db_ok, db_detail), (redis_ok, redis_detail) = await asyncio.gather(
            check_db_health(app.state.db_pool),
            check_redis_health(app.state.redis),
        )

        all_ok = db_ok and redis_ok
        payload = {
            "status": "ok" if all_ok else "degraded",
            "postgres": db_detail,
            "redis": redis_detail,
        }
        return JSONResponse(status_code=200 if all_ok else 503, content=payload)

    return app


app = create_app()
