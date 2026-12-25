"""Forwards public /api/* requests to the internal control service.

Clients need only one public host, and the control service stays private.
"""

from __future__ import annotations

from collections.abc import Iterable

import httpx
from fastapi import Request, Response

from shared.schemas import APIError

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


def filter_header_pairs(
    headers: Iterable[tuple[str, str]],
    *,
    extra_strip: frozenset[str] = frozenset(),
) -> list[tuple[str, str]]:
    """Remove headers that must not be passed on by a proxy.

    Drops the standard hop-by-hop headers, any header named inside ``Connection``, and
    the names in ``extra_strip`` (which must be lowercase).

    Returns:
        (name, value) pairs rather than a dict, because a dict would lose repeated
        headers such as Set-Cookie.
    """
    raw_list = list(headers)
    connection_tokens: set[str] = set()
    for name, value in raw_list:
        if name.lower() == "connection":
            for token in value.split(","):
                cleaned = token.strip().lower()
                if cleaned:
                    connection_tokens.add(cleaned)

    blocked = HOP_BY_HOP_HEADERS | connection_tokens | extra_strip
    return [(name, value) for name, value in raw_list if name.lower() not in blocked]


async def proxy_to_control(
    request: Request,
    path: str,
    *,
    control_url: str,
    http_client: httpx.AsyncClient,
) -> Response:
    """Send this request to the control service and return its response.

    The method, query string, body and safe headers are preserved. The whole response
    is read before it is returned, so this is not suitable for streaming.

    Raises:
        APIError: 503 ``service_unavailable`` if the control service cannot be reached.
    """
    target_url = f"{control_url.rstrip('/')}/api/{path.lstrip('/')}"
    if request.url.query:
        target_url = f"{target_url}?{request.url.query}"

    forward_headers = filter_header_pairs(
        request.headers.items(),
        extra_strip=frozenset({"host", "content-length"}),
    )
    body = await request.body()

    try:
        upstream_resp = await http_client.request(
            method=request.method,
            url=target_url,
            headers=forward_headers,
            content=body if body else None,
        )
    except (TimeoutError, httpx.HTTPError) as exc:
        raise APIError(
            503,
            "service_unavailable",
            f"Control service is unreachable ({type(exc).__name__}).",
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
