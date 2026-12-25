"""Internal control service. Clients reach it only through the gateway's /api/* proxy.

It currently serves the evaluation hooks and a health check. The admin UI, prompts
and evals will be added here.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from control.eval_hooks import router as eval_hooks_router
from shared.config import Settings, get_settings
from shared.db import check_db_health, create_db_pool
from shared.errors import register_error_handlers
from shared.pii import install_pii_logging_filter

logger = logging.getLogger(__name__)
install_pii_logging_filter()


def create_control_app(
    settings: Settings | None = None,
    db_pool: Any = None,
) -> FastAPI:
    """Build the control app. Tests can pass a fake ``db_pool`` instead of using Postgres."""
    cfg = settings or get_settings()
    install_pii_logging_filter()
    owns_db = db_pool is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Open the Postgres pool on startup and close it on shutdown.

        If Postgres is down the service still starts, and /healthz reports the problem.
        A pool passed in by a test is not closed here.
        """
        app.state.settings = cfg
        app.state.db_pool = db_pool

        if owns_db:
            try:
                app.state.db_pool = await create_db_pool(cfg)
            except Exception as exc:  # noqa: BLE001 - never log DSN/credentials
                logger.warning("Control Postgres pool init failed: %s", type(exc).__name__)
                app.state.db_pool = None

        try:
            yield
        finally:
            if owns_db and app.state.db_pool is not None:
                await app.state.db_pool.close()

    app = FastAPI(
        title="Tomato AI Platform Control Plane",
        version="0.1.0",
        lifespan=lifespan,
    )
    register_error_handlers(app)
    app.include_router(eval_hooks_router)

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        """Return 200 if Postgres responds, otherwise 503."""
        db_ok, db_detail = await check_db_health(app.state.db_pool)
        return JSONResponse(
            status_code=200 if db_ok else 503,
            content={"status": "ok" if db_ok else "degraded", "postgres": db_detail},
        )

    return app


app = create_control_app()
