"""Public gateway service: the only part of the platform that clients talk to.

Routes:
    GET  /healthz              Reports whether Postgres and Redis are reachable.
    GET  /v1/models            Lists the models in shared/models.yaml.
    GET  /v1/cache/stats       Returns per-team semantic cache hit/miss/bypass statistics.
    POST /v1/chat/completions  OpenAI-compatible chat, plain or streaming.
    *    /api/{path}           Forwarded to the internal control service.
    *    /admin, /admin/{path} Forwarded to the internal control service.
    *    /mcp                  Forwarded to the internal control service.
    *    /agent, /agent/{path} Forwarded to the internal refund agent service.

This file only wires things together. The chat logic lives in gateway/pipeline.py.
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from gateway.auth import KeyAuthenticator
from gateway.breaker import CircuitBreaker
from gateway.budget import BudgetManager
from gateway.cache import SemanticCache
from gateway.embeddings import EmbeddingClient, build_embedding_client
from gateway.guardrails.pii import install_pii_logging_filter
from gateway.home import home_page
from gateway.limits import RateLimiter
from gateway.pipeline import build_provider_adapters, handle_chat_completions
from gateway.providers.base import (
    ProviderAdapter,
    create_provider_http_client,
    disable_client_cookies,
)
from gateway.proxy import create_control_http_client, proxy_to_agent, proxy_to_control
from gateway.traces import TraceExporter, TraceRecorder
from shared.config import Settings, get_settings
from shared.db import check_db_health, create_db_pool
from shared.errors import register_error_handlers
from shared.models import ModelRegistry, get_model_registry
from shared.redis import check_redis_health, create_redis_client
from shared.schemas import APIError, ChatCompletionRequest

logger = logging.getLogger(__name__)

# Large enough for long chats, small enough that a few requests cannot fill the memory.
MAX_REQUEST_BYTES = 4 * 1024 * 1024
install_pii_logging_filter()

PROXY_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"]


def _reject_non_finite_json(constant: str) -> None:
    """Refuse NaN and Infinity in JSON request bodies."""
    raise ValueError(f"Non-finite JSON constant not allowed: {constant}")


async def _parse_chat_body(request: Request) -> ChatCompletionRequest:
    """Parse and validate ``ChatCompletionRequest`` after API-key authentication.

    Parsing after authentication guarantees unauthenticated requests return 401 without
    creating traces, while authenticated callers sending malformed bodies receive 400
    ``invalid_request`` with ``X-Tomato-Trace-Id`` and a recorded trace.
    """
    raw = await request.body()
    if not raw or not raw.strip():
        raise APIError(400, "invalid_request", "Request body must be a JSON object.")

    try:
        parsed = json.loads(raw, parse_constant=_reject_non_finite_json)
    except (ValueError, RecursionError) as exc:  # RecursionError: nested far too deeply
        raise APIError(400, "invalid_request", "Request body must be valid JSON.") from exc

    if not isinstance(parsed, dict):
        raise APIError(400, "invalid_request", "Request body must be a JSON object.")

    try:
        return ChatCompletionRequest.model_validate(parsed)
    except ValidationError as exc:
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = first.get("loc") or ()
        param = ".".join(str(part) for part in loc if part != "body") or None
        msg = str(first.get("msg") or "Invalid request payload.")
        raise APIError(400, "invalid_request", msg, param=param) from exc


def create_app(
    settings: Settings | None = None,
    db_pool: Any = None,
    redis_client: Any = None,
    http_client: httpx.AsyncClient | None = None,
    control_http_client: httpx.AsyncClient | None = None,
    providers: dict[str, ProviderAdapter] | None = None,
    model_registry: ModelRegistry | None = None,
    breaker: CircuitBreaker | None = None,
    rate_limiter: RateLimiter | None = None,
    budget_manager: BudgetManager | None = None,
    embedding_client: EmbeddingClient | None = None,
    semantic_cache: SemanticCache | None = None,
    trace_exporter: TraceExporter | None = None,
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
    owns_control_http = control_http_client is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        """Open shared resources before the first request and close them on shutdown.

        Shutdown order:
            1. Drain in-flight background tasks (breaker, TTFT, cache, settlements).
            2. Flush the trace queue to Redis for at most 5 seconds.
            3. Close owned HTTP clients, Postgres pool, and finally Redis.
        """
        app.state.settings = cfg
        app.state.registry = registry
        app.state.authenticator = KeyAuthenticator()
        app.state.db_pool = db_pool
        app.state.redis = redis_client
        app.state.http_client = disable_client_cookies(
            http_client if http_client is not None else create_provider_http_client()
        )
        if control_http_client is not None:
            app.state.control_http_client = disable_client_cookies(control_http_client)
        elif http_client is not None:
            # Separate client (own cookie-free jar) reusing the test's custom transport.
            app.state.control_http_client = create_control_http_client(
                transport=http_client._transport  # noqa: SLF001
            )
        else:
            app.state.control_http_client = create_control_http_client()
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
        app.state.trace_exporter = (
            trace_exporter
            if trace_exporter is not None
            else TraceExporter(app.state.redis)
        )
        if trace_exporter is not None and trace_exporter._redis is None and app.state.redis is not None:  # noqa: SLF001
            trace_exporter.set_redis(app.state.redis)
        app.state.trace_exporter.start()

        try:
            yield
        finally:
            if app.state.background_tasks:
                await asyncio.gather(*list(app.state.background_tasks), return_exceptions=True)
            await app.state.trace_exporter.shutdown(timeout_s=5.0)
            if owns_control_http and app.state.control_http_client is not None:
                await app.state.control_http_client.aclose()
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
        # The other services are private, so this one limit covers all public traffic.
        max_body_size=MAX_REQUEST_BYTES,
    )
    register_error_handlers(app)

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    async def home() -> Response:
        """Show visitors what this site is and where to go."""
        return home_page()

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
    async def chat_completions(request: Request) -> Response:
        """Authenticate the caller, create one trace recorder, and run the chat pipeline."""
        # Start timing before auth so X-Tomato-Overhead-Ms captures gateway work only.
        request_start = time.perf_counter()
        redis_state = {"ok": True}
        auth_ctx = await app.state.authenticator.authenticate(
            request.headers.get("authorization"),
            redis_client=app.state.redis,
            db_pool=app.state.db_pool,
            redis_state=redis_state,
        )

        recorder = TraceRecorder(
            auth_ctx=auth_ctx,
            exporter=app.state.trace_exporter,
            request_start=request_start,
            raw_trace_group=request.headers.get("x-tomato-trace-group"),
        )
        request.state.trace_id = recorder.trace_id

        try:
            body = await _parse_chat_body(request)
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
                recorder=recorder,
                usd_inr=cfg.usd_inr,
                request_start=request_start,
                redis_state=redis_state,
                background_tasks=app.state.background_tasks,
                sleep_fn=sleep_fn,
                rng_fn=rng_fn,
            )
        except APIError as exc:
            recorder.finish(status=exc.status_code, error_code=exc.code)
            raise
        except RequestValidationError:
            recorder.finish(status=400, error_code="invalid_request")
            raise
        except Exception:
            recorder.finish(status=500, error_code="internal_error")
            raise

    @app.api_route("/api/{path:path}", methods=PROXY_METHODS)
    async def api_proxy(request: Request, path: str) -> Response:
        """Forward any /api/* request to the control service."""
        return await proxy_to_control(
            request,
            f"/api/{path}",
            control_url=cfg.control_url,
            http_client=app.state.control_http_client,
        )

    @app.api_route("/admin", methods=PROXY_METHODS)
    async def admin_root_proxy(request: Request) -> Response:
        """Forward /admin to the internal control service."""
        return await proxy_to_control(
            request,
            "/admin",
            control_url=cfg.control_url,
            http_client=app.state.control_http_client,
        )

    @app.api_route("/admin/{path:path}", methods=PROXY_METHODS)
    async def admin_subpath_proxy(request: Request, path: str) -> Response:
        """Forward any /admin/* request to the internal control service."""
        return await proxy_to_control(
            request,
            f"/admin/{path}",
            control_url=cfg.control_url,
            http_client=app.state.control_http_client,
        )

    @app.api_route("/mcp", methods=PROXY_METHODS)
    async def mcp_proxy(request: Request) -> Response:
        """Forward /mcp to the internal control service with all MCP and auth headers intact."""
        return await proxy_to_control(
            request,
            "/mcp",
            control_url=cfg.control_url,
            http_client=app.state.control_http_client,
        )

    @app.api_route("/agent", methods=PROXY_METHODS)
    async def agent_root_proxy(request: Request) -> Response:
        """Forward /agent to the internal refund agent service."""
        return await proxy_to_agent(
            request,
            "/agent",
            agent_url=cfg.agent_url,
            http_client=app.state.control_http_client,
        )

    @app.api_route("/agent/{path:path}", methods=PROXY_METHODS)
    async def agent_subpath_proxy(request: Request, path: str) -> Response:
        """Forward any /agent/* request to the internal refund agent service."""
        return await proxy_to_agent(
            request,
            f"/agent/{path}",
            agent_url=cfg.agent_url,
            http_client=app.state.control_http_client,
        )

    return app


app = create_app()
