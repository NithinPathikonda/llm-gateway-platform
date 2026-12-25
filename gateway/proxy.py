"""Forwards public ``/api/*``, ``/admin*``, ``/mcp*``, and ``/agent*`` requests to internal services.

Clients and browsers need only one public host while the control and agent services stay
private. Uses a dedicated ``httpx.AsyncClient`` configured with ``NoCookiesPolicy`` so an
authenticated visitor's ``Set-Cookie`` header is returned only to that visitor's browser
and is never saved in a shared cookie jar or replayed on another visitor's request.
"""

from __future__ import annotations

from collections.abc import Iterable
from http.cookiejar import CookieJar
from urllib.parse import quote

import httpx
from fastapi import Request, Response

from gateway.providers.base import CONNECT_TIMEOUT_S, NoCookiesPolicy
from shared.schemas import APIError

CONTROL_PROXY_READ_TIMEOUT_S = 15.0
# The refund agent loop runs for up to 60 s across 6 LLM calls, so its proxy read
# timeout must comfortably exceed 60 s instead of sharing the 15 s control limit.
AGENT_PROXY_READ_TIMEOUT_S = 75.0

# RFC 7230 hop-by-hop headers must never be forwarded across proxies.
HOP_BY_HOP_HEADERS: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

# The internal services use these for security checks. A caller must not be able to remove
# one by naming it inside ``Connection``.
PROTECTED_HEADERS: frozenset[str] = frozenset(
    {"authorization", "content-type", "cookie", "origin", "x-forwarded-proto"}
)


def create_control_http_client(
    transport: httpx.AsyncBaseTransport | None = None,
) -> httpx.AsyncClient:
    """Create the dedicated HTTP client used only for proxying to the control service.

    Never stores cookies and never follows redirects automatically so login ``303``
    responses and ``Set-Cookie`` headers pass straight back to the caller's browser.
    """
    return httpx.AsyncClient(
        cookies=CookieJar(policy=NoCookiesPolicy()),
        follow_redirects=False,
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20),
        timeout=httpx.Timeout(
            connect=CONNECT_TIMEOUT_S,
            read=CONTROL_PROXY_READ_TIMEOUT_S,
            write=10.0,
            pool=5.0,
        ),
        transport=transport,
    )


def filter_header_pairs(
    headers: Iterable[tuple[str, str]],
    *,
    extra_strip: frozenset[str] = frozenset(),
) -> list[tuple[str, str]]:
    """Remove headers that must not be passed on by a proxy.

    Drops the standard hop-by-hop headers, any header named inside ``Connection`` except
    ``PROTECTED_HEADERS``, and the names in ``extra_strip`` (which must be lowercase).

    Returns:
        ``(name, value)`` pairs rather than a dict, because a dict would lose repeated
        headers such as ``Set-Cookie``.
    """
    raw_list = list(headers)
    connection_tokens: set[str] = set()
    for name, value in raw_list:
        if name.lower() == "connection":
            for token in value.split(","):
                cleaned = token.strip().lower()
                if cleaned:
                    connection_tokens.add(cleaned)

    blocked = HOP_BY_HOP_HEADERS | (connection_tokens - PROTECTED_HEADERS) | extra_strip
    return [(name, value) for name, value in raw_list if name.lower() not in blocked]


def _resolve_target_path(path: str) -> str:
    """Return the path to call on the internal service, safely encoded.

    Bare subpaths are mapped under ``/api/``. The web framework has already decoded the
    path, so ``%2e%2e`` arrives here as ``..``. The HTTP client would resolve it and leave
    the public ``/api``, ``/admin`` or ``/agent`` area, so such paths are refused.

    Raises:
        APIError: 400 ``invalid_request`` if the path has a ``.`` or ``..`` segment.
    """
    if any(segment in {".", ".."} for segment in path.replace("\\", "/").split("/")):
        raise APIError(400, "invalid_request", "The URL path is not valid.")
    # Encode again, so a decoded "?" or "#" stays part of the path.
    path = quote(path, safe="/:@!$&'()*+,;=")
    if (
        path == "/admin"
        or path.startswith("/admin/")
        or path == "/mcp"
        or path.startswith("/mcp/")
        or path == "/agent"
        or path.startswith("/agent/")
        or path == "/api"
        or path.startswith("/api/")
    ):
        return path
    return f"/api/{path.lstrip('/')}"


async def _proxy_to_service(
    request: Request,
    path: str,
    *,
    base_url: str,
    http_client: httpx.AsyncClient,
    service_label: str,
    read_timeout_s: float,
) -> Response:
    """Forward ``request`` to an internal HTTP service and return its response.

    Preserves method, query string, body, the caller's ``Cookie`` header, and upstream
    ``Set-Cookie`` headers without retaining cookies inside ``http_client``.

    Raises:
        APIError: 503 ``service_unavailable`` if the upstream service cannot be reached.
    """
    target_path = _resolve_target_path(path)
    target_url = f"{base_url.rstrip('/')}{target_path}"
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    forward_headers = filter_header_pairs(
        request.headers.items(),
        extra_strip=frozenset({"host", "content-length", "x-tomato-client-ip"}),
    )
    if not any(name.lower() == "x-forwarded-proto" for name, _ in forward_headers):
        forward_headers.append(("x-forwarded-proto", request.url.scheme))

    body = await request.body()
    timeout = httpx.Timeout(
        connect=CONNECT_TIMEOUT_S,
        read=read_timeout_s,
        write=10.0,
        pool=5.0,
    )

    try:
        upstream_resp = await http_client.request(
            method=request.method,
            url=target_url,
            # Send bytes, because httpx refuses non-ASCII header text and a browser may send it.
            headers=[(n.encode("latin-1"), v.encode("latin-1")) for n, v in forward_headers],
            content=body if body else None,
            timeout=timeout,
        )
    except (TimeoutError, httpx.HTTPError) as exc:
        raise APIError(
            503,
            "service_unavailable",
            f"{service_label} service is unreachable ({type(exc).__name__}).",
        ) from exc

    # Strip content-encoding because httpx has already decompressed upstream_resp.content.
    # Strip content-length so Starlette computes the decompressed length accurately.
    response_headers = filter_header_pairs(
        upstream_resp.headers.multi_items(),
        extra_strip=frozenset({"content-length", "content-encoding"}),
    )
    response = Response(
        content=upstream_resp.content,
        status_code=upstream_resp.status_code,
    )
    for name, value in response_headers:
        response.headers.append(name, value)
    return response


async def proxy_to_control(
    request: Request,
    path: str,
    *,
    control_url: str,
    http_client: httpx.AsyncClient,
) -> Response:
    """Forward ``request`` to the internal control service with a 15 s read timeout."""
    return await _proxy_to_service(
        request,
        path,
        base_url=control_url,
        http_client=http_client,
        service_label="Control",
        read_timeout_s=CONTROL_PROXY_READ_TIMEOUT_S,
    )


async def proxy_to_agent(
    request: Request,
    path: str,
    *,
    agent_url: str,
    http_client: httpx.AsyncClient,
) -> Response:
    """Forward ``request`` to the internal refund agent service with a 75 s read timeout."""
    return await _proxy_to_service(
        request,
        path,
        base_url=agent_url,
        http_client=http_client,
        service_label="Agent",
        read_timeout_s=AGENT_PROXY_READ_TIMEOUT_S,
    )
