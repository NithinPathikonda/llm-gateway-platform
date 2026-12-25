"""Public gateway service: the only part of the platform that clients talk to.

Routes:
    GET  /healthz              Reports whether Postgres and Redis are reachable.
    GET  /v1/models            Lists the models in shared/models.yaml.
    GET  /v1/cache/stats       Returns per-team semantic cache hit/miss/bypass statistics.
    POST /v1/chat/completions  OpenAI-compatible chat, plain or streaming.
    *    /api/{path}           Forwarded to the internal control service.

This file only wires things together. The chat logic lives in gateway/pipeline.py.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse

from gateway.auth import KeyAuthenticator
from gateway.breaker import CircuitBreaker
from gateway.budget import BudgetManager
from gateway.cache import SemanticCache
from gateway.embeddings import EmbeddingClient, build_embedding_client
from gateway.guardrails.pii import install_pii_logging_filter
from gateway.limits import RateLimiter
from gateway.pipeline import build_provider_adapters, handle_chat_completions
from gateway.providers.base import ProviderAdapter, create_provider_http_client
from gateway.proxy import proxy_to_control
from shared.config import Settings, get_settings
from shared.db import check_db_health, create_db_pool
from shared.errors import register_error_handlers
from shared.models import ModelRegistry, get_model_registry
from shared.redis import check_redis_health, create_redis_client
from shared.schemas import ChatCompletionRequest

logger = logging.getLogger(__name__)
install_pii_logging_filter()


def create_app(
    settings: Settings | None = None,
    db_pool: Any = None,
    redis_client: Any = None,
    http_client: httpx.AsyncClient | None = None,
    providers: dict[str, ProviderAdapter] | None = None,
    model_registry: ModelRegistry | None = None,
    breaker: CircuitBreaker | None = None,
    rate_limiter: RateLimiter | None = None,
    budget_manager: BudgetManager | None = None,
    embedding_client: EmbeddingClient | None = None,
    semantic_cache: SemanticCache | None = None,
    sleep_fn: Callable[[float], Awaitable[Any]] = asyncio.sleep,
    rng_fn: Callable[[], float] = random.random,
) -> FastAPI:
    """Build the gateway app and connect its dependencies.

    Every argument is optional. In production they are all omitted and real clients
    are created. Tests pass fakes, so they need no network, Postgres or Redis.

    The app closes only the clients it created itself (the ``owns_*`` flags). A client
    passed in by a test stays open, because the test is responsible for it.
    """
    cfg = settings or get_settings()
    install_pii_logging_filter()
    registry = model_registry or get_model_registry()
    owns_db = db_pool is None
    owns_redis = redis_client is None
    owns_http = http_client is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Open shared resources before the first request and close them on shutdown.

        A Postgres or Redis failure here is logged but does not stop startup, so the
        service can still answer /healthz and report what is wrong. Any in-flight
        background tasks (breaker, TTFT, and budget settlement writes) are drained
        before closing Redis.
        """
        app.state.settings = cfg
        app.state.registry = registry
        app.state.authenticator = KeyAuthenticator()
        app.state.db_pool = db_pool
        app.state.redis = redis_client
        app.state.http_client = http_client or create_provider_http_client()
        app.state.background_tasks = set()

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

        app.state.breaker = (
            breaker if breaker is not None else CircuitBreaker(app.state.redis)
        )
        app.state.rate_limiter = (
            rate_limiter if rate_limiter is not None else RateLimiter(app.state.redis)
        )
        app.state.budget_manager = (
            budget_manager
            if budget_manager is not None
            else BudgetManager(
                app.state.redis,
                db_pool=app.state.db_pool,
                platform_daily_cap_inr=cfg.platform_daily_cap_inr,
            )
        )
        app.state.providers = (
            providers
            if providers is not None
            else build_provider_adapters(cfg, registry, app.state.http_client)
        )
        app.state.embedding_client = (
            embedding_client
            if embedding_client is not None
            else build_embedding_client(cfg, registry, app.state.http_client)
        )
        default_emb_model = (
            registry.embeddings.model if registry.embeddings is not None else "gemini-embedding-2"
        )
        app.state.semantic_cache = (
            semantic_cache
            if semantic_cache is not None
            else SemanticCache(
                redis_client=app.state.redis,
                db_pool=app.state.db_pool,
                embedding_client=app.state.embedding_client,
                embedding_model_name=default_emb_model,
            )
        )

        try:
            yield
        finally:
            if app.state.background_tasks:
                await asyncio.gather(*list(app.state.background_tasks), return_exceptions=True)
            if owns_http and app.state.http_client is not None:
                await app.state.http_client.aclose()
            if owns_db and app.state.db_pool is not None:
                await app.state.db_pool.close()
            if owns_redis and app.state.redis is not None:
                await app.state.redis.aclose()

    app = FastAPI(
        title="Tomato AI Platform Gateway",
        version="0.1.0",
        lifespan=lifespan,
    )
    register_error_handlers(app)

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        """Return 200 if Postgres and Redis both respond, otherwise 503.

        Also retries creating the Postgres pool if that failed at startup, so the
        service can recover without a restart.
        """
        if owns_db and app.state.db_pool is None:
            try:
                app.state.db_pool = await create_db_pool(cfg)
                app.state.budget_manager.set_db_pool(app.state.db_pool)
                app.state.semantic_cache.set_db_pool(app.state.db_pool)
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

    @app.get("/v1/models")
    async def list_models(request: Request) -> JSONResponse:
        """Return every registered model in OpenAI's list format. Requires a valid API key."""
        await app.state.authenticator.authenticate(
            request.headers.get("authorization"),
            redis_client=app.state.redis,
            db_pool=app.state.db_pool,
        )
        data = [
            {
                "id": m.id,
                "object": "model",
                "owned_by": m.provider,
            }
            for m in app.state.registry.models
        ]
        return JSONResponse(status_code=200, content={"object": "list", "data": data})

    @app.get("/v1/cache/stats")
    async def cache_stats(request: Request) -> JSONResponse:
        """Return semantic cache hits, misses, bypasses, and hit_rate for the caller's team."""
        auth_ctx = await app.state.authenticator.authenticate(
            request.headers.get("authorization"),
            redis_client=app.state.redis,
            db_pool=app.state.db_pool,
        )
        stats = await app.state.semantic_cache.get_stats(auth_ctx.team_id)
        return JSONResponse(status_code=200, content=stats)

    @app.post("/v1/chat/completions")
    async def chat_completions(
        request: Request,
        body: ChatCompletionRequest,
    ) -> Response:
        """Authenticate the caller, then hand the request to the chat pipeline."""
        # Start timing before auth so X-Tomato-Overhead-Ms captures gateway work only.
        request_start = time.perf_counter()
        redis_state = {"ok": True}
        auth_ctx = await app.state.authenticator.authenticate(
            request.headers.get("authorization"),
            redis_client=app.state.redis,
            db_pool=app.state.db_pool,
            redis_state=redis_state,
        )
        return await handle_chat_completions(
            raw_request=request,
            body=body,
            auth_ctx=auth_ctx,
            registry=app.state.registry,
            adapters=app.state.providers,
            redis_client=app.state.redis,
            db_pool=app.state.db_pool,
            breaker=app.state.breaker,
            rate_limiter=app.state.rate_limiter,
            budget_manager=app.state.budget_manager,
            semantic_cache=app.state.semantic_cache,
            usd_inr=cfg.usd_inr,
            request_start=request_start,
            redis_state=redis_state,
            background_tasks=app.state.background_tasks,
            sleep_fn=sleep_fn,
            rng_fn=rng_fn,
        )

    @app.api_route(
        "/api/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
    )
    async def api_proxy(request: Request, path: str) -> Response:
        """Forward any /api/* request to the control service, which has no public URL."""
        return await proxy_to_control(
            request,
            path,
            control_url=cfg.control_url,
            http_client=app.state.http_client,
        )

    return app


app = create_app()
