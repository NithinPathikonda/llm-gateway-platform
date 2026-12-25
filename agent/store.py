"""Short-lived server-side conversation state stored under unguessable expiring IDs.

Each conversation gets:
- A 256-bit random ``conversation_id`` (never accepted if invented by a caller).
- A stable ``trace_group`` sent as ``X-Tomato-Trace-Group`` on every LLM call in that
  conversation so all steps and follow-up turns appear together under ``/admin/traces``.
- A short rolling history of redacted user/assistant messages and rendered UI turns,
  expiring automatically after 30 minutes of inactivity.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from shared.pii import redact_text

logger = logging.getLogger(__name__)

CONVERSATION_COOKIE_NAME = "tomato_agent_cid"
CONVERSATION_TTL_S = 1800  # 30 minutes
MAX_HISTORY_MESSAGES = 8  # Last 4 user/assistant exchanges
MAX_UI_TURNS = 8
MAX_MEMORY_SESSIONS = 256
REDIS_STORE_TIMEOUT_S = 0.5

_CONV_ID_RE = re.compile(r"^[A-Za-z0-9_-]{32,64}$")


def new_conversation_id() -> str:
    """Generate a 256-bit cryptographically random URL-safe conversation identifier."""
    return secrets.token_urlsafe(32)


def new_trace_group() -> str:
    """Generate a trace-group ID safe from accidental PII-pattern collisions.

    Breaking 16 hex chars into 4-char underscore segments guarantees it matches the
    gateway's ``^[A-Za-z0-9._:-]{1,64}$`` rule while never accidentally forming a
    10-char PAN, 10-digit phone number, or 12-digit Aadhaar sequence.
    """
    raw = secrets.token_hex(8)
    return f"ag_{raw[0:4]}_{raw[4:8]}_{raw[8:12]}_{raw[12:16]}"


@dataclass
class ConversationState:
    """Compact serializable conversation state kept in Redis (with memory fallback)."""

    conversation_id: str
    trace_group: str
    messages: list[dict[str, str]] = field(default_factory=list)
    turns: list[dict[str, Any]] = field(default_factory=list)

    def append_turn(
        self,
        *,
        user_message: str,
        reply: str,
        steps: list[dict[str, Any]],
        db_outcomes: list[dict[str, Any]],
        status_note: str | None = None,
    ) -> None:
        """Record a completed turn with PII redacted and cap stored history length."""
        clean_user = redact_text(user_message)
        clean_reply = redact_text(reply)

        self.messages.append({"role": "user", "content": clean_user})
        self.messages.append({"role": "assistant", "content": clean_reply})
        if len(self.messages) > MAX_HISTORY_MESSAGES:
            self.messages = self.messages[-MAX_HISTORY_MESSAGES:]

        self.turns.append(
            {
                "user_message": clean_user,
                "reply": clean_reply,
                "steps": steps,
                "db_outcomes": db_outcomes,
                "status_note": status_note,
            }
        )
        if len(self.turns) > MAX_UI_TURNS:
            self.turns = self.turns[-MAX_UI_TURNS:]

    def to_json(self) -> str:
        """Serialize conversation state to JSON."""
        return json.dumps(
            {
                "conversation_id": self.conversation_id,
                "trace_group": self.trace_group,
                "messages": self.messages,
                "turns": self.turns,
            },
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, raw: str) -> ConversationState | None:
        """Deserialize conversation state from JSON, returning None on corruption."""
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        cid = data.get("conversation_id")
        tgroup = data.get("trace_group")
        msgs = data.get("messages")
        turns = data.get("turns")
        if (
            not isinstance(cid, str)
            or not _CONV_ID_RE.match(cid)
            or not isinstance(tgroup, str)
            or not tgroup
            or not isinstance(msgs, list)
            or not isinstance(turns, list)
        ):
            return None
        clean_msgs = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in msgs
            if isinstance(m, dict)
            and m.get("role") in {"user", "assistant"}
            and isinstance(m.get("content"), str)
        ]
        clean_turns = [t for t in turns if isinstance(t, dict)]
        return cls(
            conversation_id=cid,
            trace_group=tgroup,
            messages=clean_msgs[-MAX_HISTORY_MESSAGES:],
            turns=clean_turns[-MAX_UI_TURNS:],
        )


class ConversationStore:
    """Expiring server-side conversation store backed by Redis with an LRU fallback."""

    def __init__(
        self,
        redis_client: Any,
        *,
        ttl_s: int = CONVERSATION_TTL_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize the store with ``ttl_s`` expiration in seconds."""
        self._redis = redis_client
        self.ttl_s = max(1, int(ttl_s))
        self._clock = clock
        self._mem: OrderedDict[str, tuple[float, str]] = OrderedDict()

    def _redis_key(self, conversation_id: str) -> str:
        """Format the Redis key for a validated conversation ID."""
        return f"agent:conv:{conversation_id}"

    async def load(self, conversation_id: str | None) -> ConversationState | None:
        """Return existing non-expired state for ``conversation_id``, or None."""
        if not conversation_id or not isinstance(conversation_id, str):
            return None
        candidate = conversation_id.strip()
        if not _CONV_ID_RE.match(candidate):
            return None

        if self._redis is not None:
            try:
                async with asyncio.timeout(REDIS_STORE_TIMEOUT_S):
                    raw = await self._redis.get(self._redis_key(candidate))
                if isinstance(raw, bytes):
                    raw = raw.decode("utf-8", errors="replace")
                if isinstance(raw, str) and raw:
                    parsed = ConversationState.from_json(raw)
                    if parsed is not None:
                        return parsed
            except Exception as exc:  # noqa: BLE001
                logger.warning("Agent Redis session load fallback (%s)", type(exc).__name__)

        return self._load_memory(candidate)

    async def get_or_create(self, conversation_id: str | None) -> ConversationState:
        """Load an existing session or mint a new random ``conversation_id``.

        Unknown caller-supplied IDs are never adopted so attackers cannot fixate sessions.
        """
        existing = await self.load(conversation_id)
        if existing is not None:
            return existing
        return ConversationState(
            conversation_id=new_conversation_id(),
            trace_group=new_trace_group(),
        )

    async def save(self, state: ConversationState) -> None:
        """Persist ``state`` and refresh its expiration window."""
        payload = state.to_json()
        self._save_memory(state.conversation_id, payload)

        if self._redis is not None:
            try:
                async with asyncio.timeout(REDIS_STORE_TIMEOUT_S):
                    await self._redis.set(
                        self._redis_key(state.conversation_id),
                        payload,
                        ex=self.ttl_s,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning("Agent Redis session save fallback (%s)", type(exc).__name__)

    def _load_memory(self, conversation_id: str) -> ConversationState | None:
        """Look up a non-expired session from the bounded in-memory fallback map."""
        now = float(self._clock())
        self._purge_expired_memory(now)
        entry = self._mem.get(conversation_id)
        if entry is None:
            return None
        exp, payload = entry
        if exp <= now:
            self._mem.pop(conversation_id, None)
            return None
        self._mem.move_to_end(conversation_id)
        return ConversationState.from_json(payload)

    def _save_memory(self, conversation_id: str, payload: str) -> None:
        """Store ``payload`` in the bounded LRU fallback map with a fresh expiration."""
        now = float(self._clock())
        self._purge_expired_memory(now)
        self._mem[conversation_id] = (now + self.ttl_s, payload)
        self._mem.move_to_end(conversation_id)
        while len(self._mem) > MAX_MEMORY_SESSIONS:
            self._mem.popitem(last=False)

    def _purge_expired_memory(self, now: float) -> None:
        """Remove any in-memory fallback sessions whose TTL has elapsed."""
        expired = [cid for cid, (exp, _) in self._mem.items() if exp <= now]
        for cid in expired:
            self._mem.pop(cid, None)
