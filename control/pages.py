"""Shared helpers for the admin pages: login check, form reading, database access, rendering.

``prompt_pages.py``, ``eval_pages.py`` and ``team_pages.py`` use these, so every page checks
the login and every form checks its CSRF token in the same way.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import parse_qs

import asyncpg
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse, RedirectResponse

from control.auth import (
    ADMIN_SECURITY_HEADERS,
    AdminSession,
    session_csrf_token,
    verify_session_csrf,
)
from control.dashboard import _current_session, _render_login_page
from shared.db import db_connection

logger = logging.getLogger(__name__)

PAGE_DB_TIMEOUT_S = 5.0
MAX_FORM_BYTES = 300_000
MICRO_INR_PER_INR = 1_000_000
MAX_PG_INT32 = 2_147_483_647


class LoginRequired(Exception):
    """The visitor is not logged in. The handler shows the login page."""


class PageError(Exception):
    """A problem to show the visitor as a page with a short message."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        """Store a message that is safe to show."""
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class Form:
    """A submitted form. A field can have several values, as checkboxes do."""

    def __init__(self, fields: dict[str, list[str]]) -> None:
        """Store the parsed fields."""
        self._fields = fields

    def text(self, name: str, *, label: str = "", max_chars: int = 200) -> str:
        """Return a trimmed value. With a ``label``, an empty value is an error."""
        value = (self._fields.get(name) or [""])[0].replace("\r\n", "\n").strip()
        if "\x00" in value:
            raise PageError("The form contains a character that cannot be saved.")
        if label and not value:
            raise PageError(f"{label} is required.")
        if len(value) > max_chars:
            raise PageError(f"{label or name} is too long (maximum {max_chars} characters).")
        return value

    def values(self, name: str) -> list[str]:
        """Return every value of a repeated field, without duplicates."""
        return list(dict.fromkeys(self._fields.get(name) or []))

    def whole_number(self, name: str, *, label: str, low: int, high: int) -> int:
        """Return a whole number between ``low`` and ``high``."""
        raw = self.text(name, label=label, max_chars=20)
        if not raw.isascii() or not raw.isdigit() or not low <= int(raw) <= high:
            raise PageError(f"{label} must be a whole number from {low:,} to {high:,}.")
        return int(raw)

    def rupees(self, name: str, *, label: str, high: int) -> int:
        """Return an amount in micro-rupees. Decimal avoids rounding errors."""
        raw = self.text(name, label=label, max_chars=20)
        try:
            amount = Decimal(raw)
        except InvalidOperation:
            amount = Decimal("NaN")
        if not amount.is_finite() or not 0 <= amount <= high:
            raise PageError(f"{label} must be an amount from 0 to {high:,} rupees.")
        return int(amount * MICRO_INR_PER_INR)


async def signed_in(request: Request) -> AdminSession:
    """Return the visitor's session. Use with ``Depends`` on every page."""
    session = _current_session(request)
    if session is None:
        raise LoginRequired
    return session


async def signed_form(request: Request) -> tuple[AdminSession, Form]:
    """Return the session and form of a POST, after checking the CSRF token."""
    session = await signed_in(request)
    raw = await request.body()
    if len(raw) > MAX_FORM_BYTES:
        raise PageError("The form is too large.", status_code=413)
    form = Form(parse_qs(raw.decode("utf-8", errors="replace"), keep_blank_values=True))
    if not verify_session_csrf(request.app.state.settings, session, form.text("csrf_token")):
        raise PageError("This form has expired. Go back, reload and try again.", status_code=403)
    return session, form


@asynccontextmanager
async def page_connection(request: Request) -> AsyncIterator[Any]:
    """Open a time-limited database connection, turning outages into a readable page.

    A broken unique rule passes through, so the caller can say what was duplicated.
    """
    pool = request.app.state.db_pool
    if pool is None:
        raise PageError("The database is unavailable. Try again shortly.", status_code=503)
    try:
        async with db_connection(pool, PAGE_DB_TIMEOUT_S) as conn:
            yield conn
    except (PageError, asyncpg.UniqueViolationError):
        raise
    except Exception as exc:  # noqa: BLE001 - show no database details
        logger.warning("Admin page query failed (%s)", type(exc).__name__)
        raise PageError(
            "The database is unavailable. Try again shortly.", status_code=503
        ) from exc


def render(
    request: Request,
    template: str,
    session: AdminSession,
    *,
    active_nav: str,
    status_code: int = 200,
    **values: Any,
) -> HTMLResponse:
    """Render a page with the values and security headers that every page needs."""
    html = request.app.state.jinja_env.get_template(template).render(
        session=session,
        csrf_token=session_csrf_token(request.app.state.settings, session),
        active_nav=active_nav,
        **values,
    )
    return HTMLResponse(html, status_code=status_code, headers=ADMIN_SECURITY_HEADERS)


def valid_id(number: int) -> int:
    """Return an ID from the address, or stop with 404 if no row could have it."""
    if not 0 < number <= MAX_PG_INT32:
        raise PageError("There is no such page.", status_code=404)
    return number


def go_to(path: str) -> RedirectResponse:
    """Redirect after a successful form, so reloading does not submit it again."""
    return RedirectResponse(path, status_code=303, headers=ADMIN_SECURITY_HEADERS)


async def try_redis(request: Request, action: Callable[[Any], Awaitable[Any]]) -> bool:
    """Run one Redis action. Return False if Redis is unavailable."""
    redis = request.app.state.redis
    if redis is None:
        return False
    try:
        await action(redis)
    except Exception as exc:  # noqa: BLE001 - the page explains what this means
        logger.warning("Admin page Redis call failed (%s)", type(exc).__name__)
        return False
    return True


def register_page_errors(app: FastAPI) -> None:
    """Show the login page or a readable message instead of a JSON error."""

    @app.exception_handler(LoginRequired)
    async def show_login(request: Request, _exc: LoginRequired) -> Response:
        """Show the login page."""
        return _render_login_page(request)

    @app.exception_handler(PageError)
    async def show_message(request: Request, exc: PageError) -> Response:
        """Show the message on a normal page."""
        session = _current_session(request)
        if session is None:
            return _render_login_page(request)
        return render(
            request,
            "message.html",
            session,
            active_nav="",
            status_code=exc.status_code,
            message=exc.message,
        )
