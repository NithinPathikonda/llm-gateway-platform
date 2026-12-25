"""Prompt templates: finding ``{{variables}}``, filling them in, and their Redis keys.

Shared by ``gateway/`` (fills in templates for requests), ``control/`` (saves and promotes
versions) and ``worker/`` (runs evals), so all three follow the same rules.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass

PROMPT_NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
MAX_TEMPLATE_CHARS = 8_000

# A promotion replaces the live entry at once. The short lifetime limits how long an old
# version can stay live if Redis was unreachable at that moment.
LIVE_PROMPT_TTL_S = 60
# A saved version never changes, so it can be kept longer.
PROMPT_VERSION_TTL_S = 3600

_VARIABLE_RE = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]{0,63})\s*\}\}")


@dataclass(frozen=True)
class PromptVersion:
    """One saved version of a prompt. It is never edited: a change is a new version."""

    name: str
    version: int
    template: str

    def to_json(self) -> str:
        """Return this version as JSON for Redis."""
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> PromptVersion:
        """Rebuild a version from Redis. Raises ValueError, KeyError or TypeError if damaged."""
        data = json.loads(raw)
        return cls(
            name=str(data["name"]),
            version=int(data["version"]),
            template=str(data["template"]),
        )


class MissingVariablesError(ValueError):
    """The caller left out variables that the template needs."""

    def __init__(self, names: list[str]) -> None:
        """Remember which variables are missing."""
        super().__init__(", ".join(names))
        self.names = names


def extract_variables(template: str) -> list[str]:
    """Return each variable name once, in order. ``"Hi {{name}}"`` -> ``["name"]``."""
    return list(dict.fromkeys(_VARIABLE_RE.findall(template)))


def render_template(template: str, values: Mapping[str, object]) -> str:
    """Replace every ``{{variable}}`` with its value.

    The template is scanned once. A value that itself contains ``{{other}}`` is inserted as
    plain text, so a customer's message cannot pull in another variable.

    Raises:
        MissingVariablesError: If the template needs a variable that was not given.
    """
    missing = [name for name in extract_variables(template) if name not in values]
    if missing:
        raise MissingVariablesError(missing)
    return _VARIABLE_RE.sub(lambda match: str(values[match.group(1)]), template)


def live_prompt_key(name: str) -> str:
    """Return the Redis key that holds a prompt's live version."""
    return f"cfg:prompt:{name}:live"


def prompt_version_key(name: str, version: int) -> str:
    """Return the Redis key that holds one numbered version."""
    return f"cfg:prompt:{name}:v{version}"
