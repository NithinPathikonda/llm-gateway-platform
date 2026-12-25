"""Loads a saved prompt and turns it into chat messages.

Called by ``gateway/pipeline.py`` when a request contains
``"prompt": {"name": ..., "variables": {...}, "version": ...}``. Reads Redis first and
Postgres second. Without a version, the live one is used, so promoting a version changes
the next request without a deployment.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from shared.db import db_connection
from shared.prompts import (
    LIVE_PROMPT_TTL_S,
    PROMPT_NAME_RE,
    PROMPT_VERSION_TTL_S,
    MissingVariablesError,
    PromptVersion,
    live_prompt_key,
    prompt_version_key,
    render_template,
)
from shared.schemas import APIError, ChatCompletionRequest, ChatMessage, PromptReference

logger = logging.getLogger(__name__)

REDIS_OP_TIMEOUT_S = 0.25
PROMPT_DB_TIMEOUT_S = 3.0

_PROMPT_SQL = """
SELECT p.name, v.version, v.template
FROM prompts p
JOIN prompt_versions v
  ON v.prompt_id = p.id AND v.version = COALESCE($2::integer, p.live_version)
WHERE p.name = $1
"""


async def load_prompt(
    reference: PromptReference,
    *,
    redis_client: Any,
    db_pool: Any,
    redis_state: dict[str, bool],
) -> PromptVersion:
    """Return the requested version, or the live one if no version was given.

    Raises:
        APIError: 400 if the prompt or version does not exist, 503 if Postgres is needed
            but cannot be reached.
    """
    if not PROMPT_NAME_RE.fullmatch(reference.name):
        raise _not_found(reference)
    if reference.version is None:
        key, ttl_s = live_prompt_key(reference.name), LIVE_PROMPT_TTL_S
    else:
        key = prompt_version_key(reference.name, reference.version)
        ttl_s = PROMPT_VERSION_TTL_S

    use_redis = redis_client is not None and redis_state.get("ok", True)
    if use_redis:
        try:
            async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                raw = await redis_client.get(key)
            if raw is not None:
                return PromptVersion.from_json(raw)
        except (ValueError, KeyError, TypeError):
            logger.warning("Saved prompt entry in Redis is damaged; reading Postgres")
        except Exception as exc:  # noqa: BLE001 - Postgres can still answer
            use_redis = redis_state["ok"] = False
            logger.warning("Prompt lookup in Redis failed (%s)", type(exc).__name__)

    prompt = await _load_from_postgres(reference, db_pool)
    if use_redis:
        try:
            async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                # NX: if a promotion wrote a newer version while we were reading Postgres,
                # keep that one instead of replacing it with ours.
                await redis_client.set(key, prompt.to_json(), ex=ttl_s, nx=True)
        except Exception as exc:  # noqa: BLE001
            redis_state["ok"] = False
            logger.warning("Prompt save in Redis failed (%s)", type(exc).__name__)
    return prompt


async def _load_from_postgres(reference: PromptReference, db_pool: Any) -> PromptVersion:
    """Read one version from Postgres, within a time limit."""
    if db_pool is None:
        raise APIError(503, "service_unavailable", "Prompt storage is unavailable.")
    try:
        async with db_connection(db_pool, PROMPT_DB_TIMEOUT_S) as conn:
            row = await conn.fetchrow(_PROMPT_SQL, reference.name, reference.version)
    except Exception as exc:  # noqa: BLE001 - a database failure is not the client's mistake
        logger.warning("Prompt lookup in Postgres failed (%s)", type(exc).__name__)
        raise APIError(
            503, "service_unavailable", "Prompt storage is temporarily unavailable."
        ) from exc
    if row is None:
        raise _not_found(reference)
    return PromptVersion(row["name"], int(row["version"]), row["template"])


def _not_found(reference: PromptReference) -> APIError:
    """Build the error for a prompt that does not exist or has nothing live."""
    detail = "has no live version" if reference.version is None else "has no such version"
    return APIError(
        400,
        "invalid_request",
        f"The prompt was not found or {detail}.",
        param="prompt.name" if reference.version is None else "prompt.version",
    )


def apply_prompt(body: ChatCompletionRequest, prompt: PromptVersion) -> ChatCompletionRequest:
    """Return a copy of ``body`` with the filled-in prompt added to its messages.

    The prompt is the system message. If the caller sent no messages it is the user
    message instead, because providers need at least one.

    Raises:
        APIError: 400 ``missing_prompt_variable`` naming every variable that was left out.
    """
    assert body.prompt is not None
    try:
        text = render_template(prompt.template, body.prompt.variables)
    except MissingVariablesError as exc:
        raise APIError(
            400,
            "missing_prompt_variable",
            f"Missing prompt variables: {', '.join(exc.names)}.",
            param="prompt.variables",
        ) from exc
    role = "system" if body.messages else "user"
    messages = [ChatMessage(role=role, content=text), *body.messages]
    return body.model_copy(update={"messages": messages, "prompt": None})
