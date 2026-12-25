"""Admin pages for prompts: list, create, add a version, compare versions and promote one.

A saved version never changes. Promoting only moves the "live" pointer, so going back to an
older version is the same action.
"""

from __future__ import annotations

import difflib
from typing import Annotated, Any

import asyncpg
from fastapi import APIRouter, Depends, Request, Response

from control.auth import AdminSession
from control.pages import (
    Form,
    PageError,
    go_to,
    page_connection,
    render,
    signed_form,
    signed_in,
    try_redis,
)
from shared.prompts import (
    LIVE_PROMPT_TTL_S,
    MAX_TEMPLATE_CHARS,
    PROMPT_NAME_RE,
    PromptVersion,
    extract_variables,
    live_prompt_key,
)

router = APIRouter(prefix="/admin/prompts", tags=["admin"])

Session = Annotated[AdminSession, Depends(signed_in)]
SignedForm = Annotated[tuple[AdminSession, Form], Depends(signed_form)]

MAX_PROMPTS = 200


@router.get("")
async def list_prompts(request: Request, session: Session) -> Response:
    """Show every prompt with its live and newest version."""
    async with page_connection(request) as conn:
        prompts = await conn.fetch(
            """
            SELECT p.name, p.live_version, MAX(v.version) AS newest
            FROM prompts p LEFT JOIN prompt_versions v ON v.prompt_id = p.id
            GROUP BY p.id ORDER BY p.name
            """
        )
    return render(request, "prompts.html", session, active_nav="prompts", prompts=prompts)


@router.post("")
async def create_prompt(request: Request, signed: SignedForm) -> Response:
    """Create a prompt with version 1, which is live from the start."""
    _, form = signed
    name = form.text("name", label="Name", max_chars=64)
    template = form.text("template", label="Template", max_chars=MAX_TEMPLATE_CHARS)
    if not PROMPT_NAME_RE.fullmatch(name):
        raise PageError("Use only small letters, digits, - and _ in the name.")
    try:
        async with page_connection(request) as conn, conn.transaction():
            if await conn.fetchval("SELECT COUNT(*) FROM prompts") >= MAX_PROMPTS:
                raise PageError("There are too many prompts.")
            prompt_id = await conn.fetchval(
                "INSERT INTO prompts (name, live_version) VALUES ($1, 1) RETURNING id", name
            )
            await _insert_version(conn, prompt_id, 1, template)
    except asyncpg.UniqueViolationError as exc:
        raise PageError(f"A prompt called {name} already exists.") from exc
    return go_to(f"/admin/prompts/{name}")


@router.get("/{name}")
async def show_prompt(request: Request, name: str, session: Session) -> Response:
    """Show a prompt's versions and the difference between two of them."""
    async with page_connection(request) as conn:
        prompt = await conn.fetchrow("SELECT id, name, live_version FROM prompts WHERE name = $1", name)
        if prompt is None:
            raise PageError("There is no such prompt.", status_code=404)
        versions = await conn.fetch(
            """
            SELECT version, template, variables, created_at FROM prompt_versions
            WHERE prompt_id = $1 ORDER BY version DESC
            """,
            prompt["id"],
        )
    templates = {row["version"]: row["template"] for row in versions}
    newest = max(templates)
    old = _chosen_version(request, "old", templates, prompt["live_version"] or newest)
    new = _chosen_version(request, "new", templates, newest)
    return render(
        request,
        "prompt_detail.html",
        session,
        active_nav="prompts",
        prompt=prompt,
        versions=versions,
        newest=newest,
        old=old,
        new=new,
        diff_lines=diff_templates(templates[old], templates[new]),
        promoted=request.query_params.get("promoted"),
    )


@router.post("/{name}/versions")
async def add_version(request: Request, name: str, signed: SignedForm) -> Response:
    """Save a changed template as the next version. It is not live until promoted."""
    _, form = signed
    template = form.text("template", label="Template", max_chars=MAX_TEMPLATE_CHARS)
    async with page_connection(request) as conn, conn.transaction():
        # The lock makes two people saving at once get two different numbers.
        prompt_id = await conn.fetchval("SELECT id FROM prompts WHERE name = $1 FOR UPDATE", name)
        if prompt_id is None:
            raise PageError("There is no such prompt.", status_code=404)
        newest = await conn.fetchrow(
            """
            SELECT version, template FROM prompt_versions
            WHERE prompt_id = $1 ORDER BY version DESC LIMIT 1
            """,
            prompt_id,
        )
        if newest["template"] == template:
            raise PageError("The template is the same as the newest version.")
        await _insert_version(conn, prompt_id, newest["version"] + 1, template)
    return go_to(f"/admin/prompts/{name}")


@router.post("/{name}/promote")
async def promote_version(request: Request, name: str, signed: SignedForm) -> Response:
    """Make a version live. The gateway uses it from the next request."""
    _, form = signed
    version = form.whole_number("version", label="Version", low=1, high=2_147_483_647)
    async with page_connection(request) as conn:
        template = await conn.fetchval(
            """
            UPDATE prompts p SET live_version = v.version
            FROM prompt_versions v
            WHERE p.name = $1 AND v.prompt_id = p.id AND v.version = $2
            RETURNING v.template
            """,
            name,
            version,
        )
    if template is None:
        raise PageError("There is no such version.", status_code=404)

    # Write the new version instead of deleting the old one. The gateway only fills in a
    # missing entry, so a slower request cannot put the old version back.
    value = PromptVersion(name, version, template).to_json()
    updated = await try_redis(
        request, lambda redis: redis.set(live_prompt_key(name), value, ex=LIVE_PROMPT_TTL_S)
    )
    return go_to(f"/admin/prompts/{name}?promoted={'now' if updated else 'soon'}")


async def _insert_version(conn: Any, prompt_id: int, version: int, template: str) -> None:
    """Save one version together with the variables found in its text."""
    await conn.execute(
        """
        INSERT INTO prompt_versions (prompt_id, version, template, variables)
        VALUES ($1, $2, $3, $4)
        """,
        prompt_id,
        version,
        template,
        extract_variables(template),
    )


def _chosen_version(request: Request, field: str, templates: dict[int, str], default: int) -> int:
    """Return the version picked in the address, or ``default`` if it does not exist."""
    raw = request.query_params.get(field, "")
    chosen = int(raw) if raw.isascii() and raw.isdigit() and len(raw) < 10 else default
    return chosen if chosen in templates else default


def diff_templates(old: str, new: str) -> list[tuple[str, str]]:
    """Return (kind, line) pairs, where kind is ``added``, ``removed`` or ``same``."""
    kinds = {"+ ": "added", "- ": "removed", "  ": "same"}
    return [
        (kinds[line[:2]], line[2:])
        for line in difflib.ndiff(old.splitlines(), new.splitlines())
        if line[:2] in kinds
    ]
