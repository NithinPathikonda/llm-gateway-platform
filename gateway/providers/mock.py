"""In-memory fake provider adapter used by automated tests.

Implements ``ProviderAdapter`` with preset replies, tool calls, stream chunks, or errors,
recording every call in ``self.calls`` so tests never touch the network or spend quota.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from gateway.providers.base import (
    CompletionResult,
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    Usage,
)
from shared.models import ModelConfig


class MockProviderAdapter(ProviderAdapter):
    """Returns preset answers and records every call in ``self.calls``."""

    def __init__(
        self,
        *,
        provider_name: str = "mock",
        reply_text: str = "Mock response",
        stream_chunks: list[str] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        error_before_first_chunk: ProviderError | None = None,
        error_after_first_chunk: ProviderError | None = None,
        chunk_delay_s: float = 0.0,
    ) -> None:
        """Choose how the fake provider should behave.

        Args:
            provider_name: Name to report as the provider.
            reply_text: Answer returned by ``complete``.
            stream_chunks: Pieces of text yielded by ``stream``.
            tool_calls: If set, ``complete`` returns these instead of text.
            error_before_first_chunk: Raised at once by both ``complete`` and ``stream``.
            error_after_first_chunk: Raised by ``stream`` after one chunk.
            chunk_delay_s: Pause before each streamed piece, to imitate a slow provider.
        """
        self.provider_name = provider_name
        self.reply_text = reply_text
        self.stream_chunks = stream_chunks if stream_chunks is not None else ["Mock ", "response"]
        self.tool_calls = tool_calls
        self.error_before_first_chunk = error_before_first_chunk
        self.error_after_first_chunk = error_after_first_chunk
        self.chunk_delay_s = chunk_delay_s
        self.calls: list[dict[str, Any]] = []
        self.stream_closed: bool = False

    async def complete(
        self,
        request: dict[str, Any],
        model: ModelConfig,
    ) -> CompletionResult:
        """Record the call, then return the preset answer or raise the preset error."""
        self.calls.append({"mode": "complete", "request": request, "model": model.id})
        if self.error_before_first_chunk is not None:
            raise self.error_before_first_chunk

        message: dict[str, Any] = {
            "role": "assistant",
            "content": None if self.tool_calls else self.reply_text,
        }
        finish_reason = "stop"
        if self.tool_calls:
            message["tool_calls"] = self.tool_calls
            finish_reason = "tool_calls"

        usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        payload = {
            "id": f"chatcmpl-mock-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model.id,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
        }
        return CompletionResult(
            payload=payload,
            usage=usage,
            provider=self.provider_name,
            model=model.id,
        )

    async def stream(
        self,
        request: dict[str, Any],
        model: ModelConfig,
    ) -> AsyncIterator[StreamChunk]:
        """Record the call, then yield the preset text, a finish chunk and a usage chunk.

        ``self.stream_closed`` becomes True at the end, so tests can check for cleanup.
        """
        self.calls.append({"mode": "stream", "request": request, "model": model.id})
        self.stream_closed = False

        if self.error_before_first_chunk is not None:
            raise self.error_before_first_chunk

        created = int(time.time())
        cid = f"chatcmpl-mock-{int(time.time() * 1000)}"

        try:
            for idx, piece in enumerate(self.stream_chunks):
                if self.chunk_delay_s > 0:
                    await asyncio.sleep(self.chunk_delay_s)
                delta: dict[str, Any] = {"content": piece}
                if idx == 0:
                    delta["role"] = "assistant"
                yield StreamChunk(
                    data={
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model.id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                )
                if idx == 0 and self.error_after_first_chunk is not None:
                    raise self.error_after_first_chunk

            yield StreamChunk(
                data={
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model.id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )
            usage = Usage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
            yield StreamChunk(
                data={
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model.id,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": usage.prompt_tokens,
                        "completion_tokens": usage.completion_tokens,
                        "total_tokens": usage.total_tokens,
                    },
                },
                is_usage_only=True,
                usage=usage,
            )
        finally:
            self.stream_closed = True
