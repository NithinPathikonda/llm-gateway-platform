"""Makes every error response use the same JSON format.

Clients always receive ``{"error": {"message", "type", "param", "code"}}``, whether
the error came from our code, request validation, the framework or a bug.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from shared.schemas import APIError, error_response

logger = logging.getLogger(__name__)


def _with_trace_header(
    request: Request,
    headers: dict[str, str] | None = None,
) -> dict[str, str] | None:
    """Attach ``X-Tomato-Trace-Id`` when an authenticated request already started a trace."""
    trace_id = getattr(request.state, "trace_id", None)
    if not trace_id:
        return headers
    merged = dict(headers) if headers else {}
    merged.setdefault("X-Tomato-Trace-Id", str(trace_id))
    return merged


def register_error_handlers(app: FastAPI) -> None:
    """Attach the four error handlers below to a FastAPI app."""

    @app.exception_handler(APIError)
    async def handle_api_error(request: Request, exc: APIError) -> JSONResponse:
        """Return an error that our own code raised on purpose."""
        return error_response(
            exc.status_code,
            exc.code,
            exc.message,
            error_type=exc.error_type,
            param=exc.param,
            headers=_with_trace_header(request, exc.headers),
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        """Return 400 with the first invalid field when a request body is malformed."""
        errors = exc.errors()
        first = errors[0] if errors else {}
        loc = first.get("loc") or ()
        param = ".".join(str(part) for part in loc if part != "body") or None
        msg = str(first.get("msg") or "Invalid request payload.")
        # The public contract uses 400 for bad request bodies, not FastAPI's default 422.
        return error_response(
            400,
            "invalid_request",
            msg,
            param=param,
            headers=_with_trace_header(request),
        )

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        """Reformat errors raised by the framework, such as an unknown URL."""
        code = "not_found" if exc.status_code == 404 else "invalid_request"
        if exc.status_code == 401:
            code = "invalid_api_key"
        elif exc.status_code >= 500:
            code = "internal_error"
        detail = exc.detail if isinstance(exc.detail, str) else "HTTP error"
        return error_response(
            exc.status_code,
            code,
            detail,
            headers=_with_trace_header(request),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        """Return a generic 500 for a bug.

        Only the error type is logged, because the message could contain secrets or
        customer data.
        """
        logger.error("Unhandled application error (%s)", type(exc).__name__)
        return error_response(
            500,
            "internal_error",
            "Internal server error.",
            headers=_with_trace_header(request),
        )
