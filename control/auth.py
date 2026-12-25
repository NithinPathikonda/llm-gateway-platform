"""Session authentication, HMAC cookie signing, CSRF verification, and login rate limits.

Used exclusively by ``control/`` to protect ``/admin`` and ``/admin/*`` routes.

Security choices:
- No default passwords exist: if ``SESSION_SECRET`` or a role's password is blank in
  settings, login for that role is completely disabled.
- Passwords and HMAC signatures are compared exclusively with ``hmac.compare_digest``.
- Session cookies carry ``role``, ``exp`` (12 hours), and a random ``sid`` signed with
  HMAC-SHA256, with ``HttpOnly``, ``SameSite=Lax``, ``Path=/admin``, and ``Secure`` when
  the public request arrived over HTTPS.
- All ``POST`` forms (login and logout) require a matching HMAC-verified CSRF token.
- Login rate limiting keys by target role (plus a global login POST burst cap) and never
  reads ``X-Forwarded-For``: behind the gateway proxy every request arrives from the
  gateway's address and client-sent ``X-Forwarded-For`` headers can be trivially spoofed.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import logging
import math
import secrets
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from fastapi import Request, Response

from shared.config import Settings

logger = logging.getLogger(__name__)

SESSION_COOKIE_NAME = "tomato_session"
CSRF_COOKIE_NAME = "tomato_csrf"
SESSION_TTL_S = 12 * 3600  # 12 hours
CSRF_TTL_S = 2 * 3600
VALID_ROLES: frozenset[str] = frozenset({"admin", "judge"})

LOGIN_FAIL_LIMIT = 5
LOGIN_FAIL_WINDOW_S = 300  # 5 minutes
LOGIN_BURST_LIMIT = 25
LOGIN_BURST_WINDOW_S = 60  # 1 minute
REDIS_OP_TIMEOUT_S = 0.25

ADMIN_SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'none'; "
        "style-src 'unsafe-inline'; "
        "img-src 'self' data:; "
        "form-action 'self'; "
        "frame-ancestors 'none'; "
        "base-uri 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Cache-Control": "no-store",
}


@dataclass(frozen=True)
class AdminSession:
    """Verified control-plane browser session."""

    role: str
    exp: int
    sid: str


def _same_text(given: str, expected: str) -> bool:
    """Compare two strings in constant time.

    ``compare_digest`` raises an error for text with non-ASCII characters, so a cookie
    such as ``é.é`` would cause a 500. Comparing bytes accepts any input.
    """
    return hmac.compare_digest(
        given.encode("utf-8", errors="replace"), expected.encode("utf-8", errors="replace")
    )


def is_https_request(request: Request) -> bool:
    """Return True if the public request used HTTPS (directly or via gateway proxy)."""
    if request.url.scheme.lower() == "https":
        return True
    forwarded_proto = request.headers.get("x-forwarded-proto", "")
    first_hop = forwarded_proto.split(",", 1)[0].strip().lower()
    return first_hop == "https"


def _secret_bytes(settings: Settings) -> bytes | None:
    """Return ``SESSION_SECRET`` UTF-8 bytes, or None if blank/unset."""
    if settings.session_secret is None:
        return None
    raw = settings.session_secret.get_secret_value().strip()
    return raw.encode("utf-8") if raw else None


def _role_password(settings: Settings, role: str) -> str | None:
    """Return the configured password for ``role``, or None if disabled/unknown."""
    if role == "admin" and settings.admin_password is not None:
        pw = settings.admin_password.get_secret_value()
        return pw if pw.strip() else None
    if role == "judge" and settings.judge_password is not None:
        pw = settings.judge_password.get_secret_value()
        return pw if pw.strip() else None
    return None


def enabled_login_roles(settings: Settings) -> list[str]:
    """Return the list of roles currently enabled for login."""
    if _secret_bytes(settings) is None:
        return []
    roles: list[str] = []
    for role in ("admin", "judge"):
        if _role_password(settings, role) is not None:
            roles.append(role)
    return roles


def verify_role_password(settings: Settings, role: str, password: str) -> bool:
    """Verify ``password`` for ``role`` in constant time. Never accepts blank settings."""
    if role not in VALID_ROLES or _secret_bytes(settings) is None:
        hmac.compare_digest(password.encode("utf-8"), b"disabled-login-placeholder")
        return False
    expected = _role_password(settings, role)
    if expected is None:
        hmac.compare_digest(password.encode("utf-8"), b"disabled-role-placeholder")
        return False
    return hmac.compare_digest(password.encode("utf-8"), expected.encode("utf-8"))


def create_session_cookie_value(
    settings: Settings,
    *,
    role: str,
    now_s: int | None = None,
    ttl_s: int = SESSION_TTL_S,
) -> tuple[str, AdminSession]:
    """Create a signed ``<payload_b64>.<hmac_hex>`` session token and ``AdminSession``."""
    secret = _secret_bytes(settings)
    if secret is None or role not in VALID_ROLES:
        raise ValueError("Cannot issue session cookie when SESSION_SECRET or role is invalid.")

    issued = int(time.time()) if now_s is None else int(now_s)
    session = AdminSession(
        role=role,
        exp=issued + ttl_s,
        sid=secrets.token_hex(16),
    )
    payload_bytes = json.dumps(
        {"exp": session.exp, "role": session.role, "sid": session.sid},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    b64 = base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
    sig = hmac.new(secret, b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}", session


def verify_session_cookie_value(
    settings: Settings,
    cookie_value: str | None,
    *,
    now_s: int | None = None,
) -> AdminSession | None:
    """Verify signature, payload shape, role, and expiration on ``cookie_value``."""
    secret = _secret_bytes(settings)
    if secret is None or not cookie_value or "." not in cookie_value:
        return None

    parts = cookie_value.split(".")
    if len(parts) != 2:
        return None
    b64, given_sig = parts
    if not b64 or not given_sig:
        return None

    expected_sig = hmac.new(
        secret, b64.encode("utf-8", errors="replace"), hashlib.sha256
    ).hexdigest()
    if not _same_text(given_sig, expected_sig):
        return None

    pad = "=" * ((4 - (len(b64) % 4)) % 4)
    try:
        raw_bytes = base64.urlsafe_b64decode((b64 + pad).encode("ascii"))
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None

    if not isinstance(data, dict):
        return None
    role = data.get("role")
    exp = data.get("exp")
    sid = data.get("sid")
    if role not in VALID_ROLES:
        return None
    if isinstance(exp, bool) or not isinstance(exp, int):
        return None
    if not isinstance(sid, str) or len(sid) < 16:
        return None

    current = int(time.time()) if now_s is None else int(now_s)
    if exp <= current:
        return None
    return AdminSession(role=role, exp=exp, sid=sid)


def session_csrf_token(settings: Settings, session: AdminSession) -> str:
    """Derive a deterministic CSRF token bound to an authenticated ``AdminSession``."""
    secret = _secret_bytes(settings)
    if secret is None:
        return ""
    msg = f"csrf:session:{session.role}:{session.exp}:{session.sid}".encode("utf-8")
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


def verify_session_csrf(settings: Settings, session: AdminSession, submitted: str | None) -> bool:
    """Verify a POST form ``csrf_token`` against ``session`` in constant time."""
    if not submitted:
        return False
    expected = session_csrf_token(settings, session)
    if not expected:
        return False
    return _same_text(submitted, expected)


def issue_or_reuse_login_csrf(settings: Settings, request: Request) -> tuple[str, str]:
    """Return ``(form_token, cookie_value)`` for the unauthenticated login form.

    Reuses an existing valid ``tomato_csrf`` cookie when present so multiple browser tabs
    do not invalidate one another.
    """
    secret = _secret_bytes(settings)
    if secret is None:
        return "", ""

    existing = request.cookies.get(CSRF_COOKIE_NAME, "")
    if "." in existing:
        nonce, sig = existing.split(".", 1)
        if len(nonce) >= 16:
            expected_sig = hmac.new(
                secret, f"csrf:login:{nonce}".encode("utf-8"), hashlib.sha256
            ).hexdigest()
            if _same_text(sig, expected_sig):
                return nonce, existing

    nonce = secrets.token_hex(16)
    sig = hmac.new(secret, f"csrf:login:{nonce}".encode("utf-8"), hashlib.sha256).hexdigest()
    return nonce, f"{nonce}.{sig}"


def verify_login_csrf(settings: Settings, request: Request, submitted: str | None) -> bool:
    """Verify double-submit HMAC CSRF token on ``POST /admin/login``."""
    secret = _secret_bytes(settings)
    if secret is None or not submitted:
        return False

    cookie_val = request.cookies.get(CSRF_COOKIE_NAME, "")
    if "." not in cookie_val:
        return False
    nonce, sig = cookie_val.split(".", 1)
    if not nonce or not sig:
        return False

    expected_sig = hmac.new(
        secret, f"csrf:login:{nonce}".encode("utf-8"), hashlib.sha256
    ).hexdigest()
    if not _same_text(sig, expected_sig):
        return False
    return _same_text(submitted, nonce)


def set_session_cookie(response: Response, cookie_val: str, *, secure: bool) -> None:
    """Attach the signed ``tomato_session`` cookie with strict attributes."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=cookie_val,
        max_age=SESSION_TTL_S,
        httponly=True,
        samesite="lax",
        path="/admin",
        secure=secure,
    )


def clear_session_cookie(response: Response, *, secure: bool) -> None:
    """Delete the ``tomato_session`` cookie on logout."""
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/admin",
        httponly=True,
        samesite="lax",
        secure=secure,
    )


def set_login_csrf_cookie(response: Response, cookie_val: str, *, secure: bool) -> None:
    """Attach the ``tomato_csrf`` double-submit cookie for the login page."""
    if not cookie_val:
        return
    response.set_cookie(
        key=CSRF_COOKIE_NAME,
        value=cookie_val,
        max_age=CSRF_TTL_S,
        httponly=True,
        samesite="lax",
        path="/admin",
        secure=secure,
    )


class LoginRateLimiter:
    """Proxy-safe login attempt limiter backed by Redis with an in-memory fallback.

    Never reads ``X-Forwarded-For``: all traffic arrives through the gateway proxy and
    client-supplied ``X-Forwarded-For`` headers are trivially forged. Instead, failed
    attempts are capped per target role (``admin`` / ``judge`` / ``unknown``) so one role
    cannot lock out the other, alongside a global login-POST burst limit.
    """

    def __init__(
        self,
        redis_client: Any = None,
        *,
        clock_s: Callable[[], float] = time.time,
        fail_limit: int = LOGIN_FAIL_LIMIT,
        fail_window_s: int = LOGIN_FAIL_WINDOW_S,
        burst_limit: int = LOGIN_BURST_LIMIT,
        burst_window_s: int = LOGIN_BURST_WINDOW_S,
    ) -> None:
        """Configure per-role failure threshold and global burst window."""
        self._redis = redis_client
        self._clock_s = clock_s
        self.fail_limit = fail_limit
        self.fail_window_s = fail_window_s
        self.burst_limit = burst_limit
        self.burst_window_s = burst_window_s
        self._local_failures: dict[str, deque[float]] = {}
        self._local_burst: deque[float] = deque()

    @staticmethod
    def _bucket(role: str) -> str:
        return role if role in VALID_ROLES else "unknown"

    def _prune(self, window: deque[float], cutoff: float) -> None:
        while window and window[0] <= cutoff:
            window.popleft()

    async def check_allowed(self, role: str) -> tuple[bool, int]:
        """Return ``(allowed, retry_after_s)`` before checking a submitted password."""
        now = float(self._clock_s())
        bucket = self._bucket(role)

        # Always maintain local windows so Redis failure falls over seamlessly.
        self._prune(self._local_burst, now - self.burst_window_s)
        if len(self._local_burst) >= self.burst_limit:
            retry = max(1, math.ceil((self._local_burst[0] + self.burst_window_s) - now))
            return False, retry

        role_win = self._local_failures.setdefault(bucket, deque())
        self._prune(role_win, now - self.fail_window_s)
        if len(role_win) >= self.fail_limit:
            retry = max(1, math.ceil((role_win[0] + self.fail_window_s) - now))
            return False, retry

        if self._redis is not None and hasattr(self._redis, "zremrangebyscore"):
            fail_key = f"admin:login_fail:{bucket}"
            burst_key = "admin:login_burst"
            now_ms = int(now * 1000)
            try:
                async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                    await self._redis.zremrangebyscore(
                        burst_key, "-inf", now_ms - self.burst_window_s * 1000
                    )
                    b_count = int(await self._redis.zcard(burst_key))
                    if b_count >= self.burst_limit:
                        oldest = await self._redis.zrange(burst_key, 0, 0, withscores=True)
                        oldest_ms = int(oldest[0][1]) if oldest else now_ms
                        retry = max(
                            1,
                            math.ceil(((oldest_ms + self.burst_window_s * 1000) - now_ms) / 1000.0),
                        )
                        return False, retry

                    await self._redis.zremrangebyscore(
                        fail_key, "-inf", now_ms - self.fail_window_s * 1000
                    )
                    f_count = int(await self._redis.zcard(fail_key))
                    if f_count >= self.fail_limit:
                        oldest = await self._redis.zrange(fail_key, 0, 0, withscores=True)
                        oldest_ms = int(oldest[0][1]) if oldest else now_ms
                        retry = max(
                            1,
                            math.ceil(((oldest_ms + self.fail_window_s * 1000) - now_ms) / 1000.0),
                        )
                        return False, retry

                    member = f"{now_ms}:{secrets.token_hex(6)}"
                    await self._redis.zadd(burst_key, {member: now_ms})
                    await self._redis.expire(burst_key, self.burst_window_s + 5)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Login rate-limit Redis check failed (%s)", type(exc).__name__)

        self._local_burst.append(now)
        return True, 0

    async def record_failure(self, role: str) -> None:
        """Record one failed password attempt against ``role``'s sliding window."""
        now = float(self._clock_s())
        bucket = self._bucket(role)
        role_win = self._local_failures.setdefault(bucket, deque())
        self._prune(role_win, now - self.fail_window_s)
        role_win.append(now)

        if self._redis is not None and hasattr(self._redis, "zadd"):
            fail_key = f"admin:login_fail:{bucket}"
            now_ms = int(now * 1000)
            member = f"{now_ms}:{secrets.token_hex(6)}"
            try:
                async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                    await self._redis.zadd(fail_key, {member: now_ms})
                    await self._redis.expire(fail_key, self.fail_window_s + 5)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Login rate-limit Redis record failed (%s)", type(exc).__name__)
