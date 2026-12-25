"""Internal control service. Clients reach it only through the gateway's proxy.

Serves:
    GET  /healthz                  Postgres connectivity check.
    *    /api/eval/*               Automated evaluation hooks (when EVAL_HOOKS_ENABLED=true).
    *    /admin, /admin/*          Login, dashboard, traces, teams, prompts, and evals.
    *    /mcp                      Read-only Streamable HTTP MCP analytics endpoint.
"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.routing import Route

from control.auth import LoginRateLimiter
from control.dashboard import _build_jinja_env, router as dashboard_router
from control.eval_hooks import router as eval_hooks_router
from control.eval_pages import router as eval_pages_router
from control.mcp_server import ControlMCPRuntime
from control.pages import register_page_errors
from control.prompt_pages import router as prompt_pages_router
from control.team_pages import router as team_pages_router
from shared.config import Settings, get_settings
from shared.db import check_db_health, create_db_pool
from shared.errors import register_error_handlers
from shared.pii import install_pii_logging_filter
from shared.redis import create_redis_client

logger = logging.getLogger(__name__)
install_pii_logging_filter()


def create_control_app(
    settings: Settings | None = None,
    db_pool: Any = None,
    redis_client: Any = None,
    clock_fn: Callable[[], float] = time.time,
) -> FastAPI:
    """Build the control app. Tests can pass fake ``db_pool``, ``redis_client``, and ``clock_fn``."""
    cfg = settings or get_settings()
    install_pii_logging_filter()
    owns_db = db_pool is None
    owns_redis = redis_client is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Open Postgres and Redis clients on startup and close owned ones on shutdown."""
        app.state.settings = cfg
        app.state.db_pool = db_pool
        app.state.redis = redis_client
        app.state.clock_fn = clock_fn
        app.state.jinja_env = _build_jinja_env()

        if owns_db:
            try:
                app.state.db_pool = await create_db_pool(cfg)
            except Exception as exc:  # noqa: BLE001 - never log DSN/credentials
                logger.warning("Control Postgres pool init failed: %s", type(exc).__name__)
                app.state.db_pool = None

        if owns_redis:
            try:
                app.state.redis = create_redis_client(cfg)
            except Exception as exc:  # noqa: BLE001 - never log Redis URL/password
                logger.warning("Control Redis client init failed: %s", type(exc).__name__)
                app.state.redis = None

        app.state.login_limiter = LoginRateLimiter(
            redis_client=app.state.redis,
            clock_s=clock_fn,
        )

        try:
            async with mcp_runtime.run():
                yield
        finally:
            if owns_db and app.state.db_pool is not None:
                await app.state.db_pool.close()
            if owns_redis and app.state.redis is not None:
                await app.state.redis.aclose()

    app = FastAPI(
        title="Tomato AI Platform Control Plane",
        version="0.1.0",
        lifespan=lifespan,
    )
    mcp_runtime = ControlMCPRuntime(
        settings=cfg,
        get_db_pool=lambda: app.state.db_pool,
        get_redis=lambda: app.state.redis,
        clock_fn=clock_fn,
    )
    app.state.mcp_runtime = mcp_runtime
    register_error_handlers(app)
    app.include_router(eval_hooks_router)
    app.include_router(dashboard_router)
    app.router.routes.append(
        Route("/mcp", endpoint=mcp_runtime, methods=["GET", "POST", "DELETE"])
    )
    register_page_errors(app)
    for page_router in (team_pages_router, prompt_pages_router, eval_pages_router):
        app.include_router(page_router)

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        """Return 200 if Postgres responds, otherwise 503."""
        if owns_db and app.state.db_pool is None:
            try:
                app.state.db_pool = await create_db_pool(cfg)
            except Exception:  # noqa: BLE001
                app.state.db_pool = None

        db_ok, db_detail = await check_db_health(app.state.db_pool)
        return JSONResponse(
            status_code=200 if db_ok else 503,
            content={"status": "ok" if db_ok else "degraded", "postgres": db_detail},
        )

    return app


app = create_control_app()
