"""Adapter for Anthropic's Messages API, which has its own request format.

Translates in both directions:
    OpenAI request      ->  Anthropic request     (translate_* and build_payload)
    Anthropic response  ->  OpenAI response       (_to_openai_response)
    Anthropic events    ->  OpenAI stream chunks  (stream)
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.providers.base import (
    BETWEEN_CHUNKS_TIMEOUT_S,
    FIRST_TOKEN_TIMEOUT_S,
    NON_STREAMING_TIMEOUT,
    TOTAL_TIMEOUT_S,
    CompletionResult,
    ProviderAdapter,
    ProviderError,
    StreamChunk,
    Usage,
    chunk_has_content,
    classify_http_status,
    parse_retry_after,
    safe_error_snippet,
)
from shared.models import ModelConfig

DEFAULT_ANTHROPIC_VERSION = "2026-10-21"
DEFAULT_MAX_TOKENS = 1024

STOP_REASON_MAP: dict[str, str] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}


def map_stop_reason(stop_reason: str | None) -> str | None:
    """Convert Anthropic's stop reason to OpenAI's finish reason.

    Unknown reasons become ``stop``. None means the answer has not finished.
    """
    if stop_reason is None:
        return None
    return STOP_REASON_MAP.get(stop_reason, "stop")


def _extract_text(content: Any) -> str:
    """Return message content as plain text, ignoring parts such as images."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _content_to_blocks(content: Any) -> list[dict[str, Any]]:
    """Convert OpenAI message content into Anthropic's list of content blocks.

    Parts that are not text are passed through unchanged.
    """
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    if isinstance(content, list):
        blocks: list[dict[str, Any]] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    blocks.append({"type": "text", "text": str(item.get("text", ""))})
                else:
                    blocks.append(item)
            elif isinstance(item, str):
                blocks.append({"type": "text", "text": item})
        return blocks
    return [{"type": "text", "text": str(content)}]


def _append_message(
    anthropic_messages: list[dict[str, Any]],
    role: str,
    blocks: list[dict[str, Any]],
) -> None:
    """Add content to the conversation, joining it to the last message if the role matches.

    This puts the results of parallel tool calls into one user message, as Anthropic
    expects.
    """
    if anthropic_messages and anthropic_messages[-1]["role"] == role:
        anthropic_messages[-1]["content"].extend(blocks)
    else:
        anthropic_messages.append({"role": role, "content": list(blocks)})


def translate_messages(messages: list[dict[str, Any]]) -> tuple[str | None, list[dict[str, Any]]]:
    """Convert OpenAI messages into Anthropic's (system text, messages).

    - ``system`` and ``developer`` messages are joined into one separate system text.
    - Assistant ``tool_calls`` become ``tool_use`` blocks.
    - ``tool`` messages become ``tool_result`` blocks inside a user message.
    - Tool arguments that are not valid JSON are replaced with an empty object.

    Raises:
        ProviderError: ``bad_request`` for an unknown role, for no messages besides system
            ones, or if the last message is from the assistant, which Anthropic rejects.
    """
    system_parts: list[str] = []
    anthropic_messages: list[dict[str, Any]] = []

    for msg in messages:
        role = msg.get("role")
        if role in ("system", "developer"):
            text = _extract_text(msg.get("content"))
            if text:
                system_parts.append(text)
            continue

        if role == "tool":
            tool_block = {
                "type": "tool_result",
                "tool_use_id": str(msg.get("tool_call_id") or ""),
                "content": _extract_text(msg.get("content")),
            }
            _append_message(anthropic_messages, "user", [tool_block])
            continue

        if role == "assistant":
            blocks = _content_to_blocks(msg.get("content"))
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        parsed_input = json.loads(raw_args) if raw_args.strip() else {}
                    except ValueError:
                        parsed_input = {}
                elif isinstance(raw_args, dict):
                    parsed_input = raw_args
                else:
                    parsed_input = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(tc.get("id") or ""),
                        "name": str(fn.get("name") or ""),
                        "input": parsed_input,
                    }
                )
            _append_message(anthropic_messages, "assistant", blocks)
            continue

        if role == "user":
            blocks = _content_to_blocks(msg.get("content"))
            _append_message(anthropic_messages, "user", blocks)
            continue

        raise ProviderError(
            "bad_request",
            provider="anthropic",
            status=400,
            message=f"Unsupported message role for Anthropic: {role}",
        )

    if not anthropic_messages:
        raise ProviderError(
            "bad_request",
            provider="anthropic",
            status=400,
            message="At least one non-system message is required.",
        )

    if anthropic_messages[-1]["role"] == "assistant":
        raise ProviderError(
            "bad_request",
            provider="anthropic",
            status=400,
            message="Anthropic does not support a final assistant prefill message.",
        )

    system_text = "\n\n".join(system_parts) if system_parts else None
    return system_text, anthropic_messages


def translate_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI function tools into Anthropic tools, skipping any other type."""
    translated: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") != "function":
            continue
        fn = tool.get("function") or {}
        item: dict[str, Any] = {
            "name": fn["name"],
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        }
        if fn.get("description"):
            item["description"] = fn["description"]
        translated.append(item)
    return translated


def translate_tool_choice(tool_choice: str | dict[str, Any]) -> dict[str, Any]:
    """Convert OpenAI's tool_choice into Anthropic's format.

    ``required`` becomes ``any``, and a named function becomes ``tool``. ``auto`` and
    ``none`` keep their meaning. Anything unrecognised becomes ``auto``.
    """
    if isinstance(tool_choice, str):
        if tool_choice == "required":
            return {"type": "any"}
        if tool_choice in ("auto", "none"):
            return {"type": tool_choice}
        return {"type": "auto"}

    if isinstance(tool_choice, dict):
        if tool_choice.get("type") == "function":
            name = (tool_choice.get("function") or {}).get("name")
            if name:
                return {"type": "tool", "name": name}
    return {"type": "auto"}


def translate_response_format(response_format: dict[str, Any]) -> dict[str, Any] | None:
    """Convert a JSON schema response format to Anthropic's, or return None.

    None means there is nothing to send, as with ``json_object``, which has no schema.
    """
    if response_format.get("type") == "json_schema":
        js = response_format.get("json_schema") or {}
        schema = js.get("schema")
        if schema is not None:
            return {"format": {"type": "json_schema", "schema": schema}}
    return None


class AnthropicAdapter(ProviderAdapter):
    """Calls Anthropic's /v1/messages endpoint."""

    provider_name = "anthropic"

    def __init__(
        self,
        *,
        api_key: str,
        http_client: httpx.AsyncClient,
        base_url: str = "https://api.anthropic.com",
        api_version: str = DEFAULT_ANTHROPIC_VERSION,
        first_token_timeout_s: float | None = None,
    ) -> None:
        """Store the address, key and API version. The HTTP client is shared, not owned."""
        self._api_key = api_key
        self._client = http_client
        self._base_url = base_url.rstrip("/")
        self._api_version = api_version
        self._first_token_timeout_s = first_token_timeout_s

    def _headers(self) -> dict[str, str]:
        """Return the request headers. They contain the API key, so never log them."""
        return {
            "x-api-key": self._api_key,
            "anthropic-version": self._api_version,
            "content-type": "application/json",
        }

    def build_payload(
        self,
        request: dict[str, Any],
        model: ModelConfig,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        """Build the request body to send to Anthropic.

        ``temperature``, ``top_p`` and ``top_k`` are left out because this API version rejects
        them. ``max_tokens`` is mandatory for Anthropic, so it defaults to 1024.
        """
        system_text, messages = translate_messages(request["messages"])
        max_tokens = (
            request.get("max_completion_tokens")
            or request.get("max_tokens")
            or DEFAULT_MAX_TOKENS
        )

        payload: dict[str, Any] = {
            "model": model.id,
            "max_tokens": int(max_tokens),
            "messages": messages,
            "stream": stream,
        }
        if system_text:
            payload["system"] = system_text

        stop = request.get("stop")
        if isinstance(stop, str):
            payload["stop_sequences"] = [stop]
        elif isinstance(stop, list):
            payload["stop_sequences"] = [str(s) for s in stop]

        if request.get("tools"):
            payload["tools"] = translate_tools(request["tools"])
            if request.get("tool_choice") is not None:
                payload["tool_choice"] = translate_tool_choice(request["tool_choice"])

        if request.get("response_format"):
            output_config = translate_response_format(request["response_format"])
            if output_config is not None:
                payload["output_config"] = output_config

        # Apply model settings from models.yaml (e.g. thinking: {"type": "disabled"}).
        for key, value in model.extra_params.items():
            payload.setdefault(key, value)

        return payload

    def _to_openai_response(self, data: Any, model: ModelConfig) -> CompletionResult:
        """Check an Anthropic response and convert it to OpenAI's format.

        Text blocks are joined and ``tool_use`` blocks become ``tool_calls``. Other blocks,
        such as thinking, are ignored.

        Raises:
            ProviderError: ``server_error`` if the content is malformed, or is empty without
                the model having refused.
        """
        if not isinstance(data, dict):
            raise ProviderError(
                "server_error",
                provider=self.provider_name,
                status=200,
                message="anthropic returned non-object JSON body",
            )

        content_blocks = data.get("content")
        stop_reason = data.get("stop_reason")
        if not isinstance(content_blocks, list) or any(
            not isinstance(b, dict) for b in content_blocks
        ):
            raise ProviderError(
                "server_error",
                provider=self.provider_name,
                status=200,
                message="anthropic returned missing or malformed content",
            )
        # Empty content is only valid on a refusal; otherwise treat as malformed 200.
        if len(content_blocks) == 0 and stop_reason != "refusal":
            raise ProviderError(
                "server_error",
                provider=self.provider_name,
                status=200,
                message="anthropic returned empty content without refusal",
            )

        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []

        for block in content_blocks:
            btype = block.get("type")
            if btype == "text":
                text_parts.append(str(block.get("text", "")))
            elif btype == "tool_use":
                tool_calls.append(
                    {
                        "id": str(block.get("id", "")),
                        "type": "function",
                        "function": {
                            "name": str(block.get("name", "")),
                            "arguments": json.dumps(block.get("input") or {}),
                        },
                    }
                )
            # Ignore thinking and unknown content block types.

        message: dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts) if text_parts else (None if tool_calls else ""),
        }
        if tool_calls:
            message["tool_calls"] = tool_calls

        raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        input_tokens = int(raw_usage.get("input_tokens") or 0)
        output_tokens = int(raw_usage.get("output_tokens") or 0)
        usage = Usage(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        )

        payload = {
            "id": data.get("id") or f"chatcmpl-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": data.get("model") or model.id,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": map_stop_reason(stop_reason),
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

    async def complete(
        self,
        request: dict[str, Any],
        model: ModelConfig,
    ) -> CompletionResult:
        """Send a request and return the whole answer in OpenAI's format.

        Raises:
            ProviderError: On a timeout, connection failure, error status or invalid body.
        """
        payload = self.build_payload(request, model, stream=False)
        url = f"{self._base_url}/v1/messages"

        try:
            async with asyncio.timeout(TOTAL_TIMEOUT_S):
                resp = await self._client.post(
                    url,
                    headers=self._headers(),
                    json=payload,
                    timeout=NON_STREAMING_TIMEOUT,
                )
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ProviderError(
                "timeout",
                provider=self.provider_name,
                message="anthropic request timed out",
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                "connection",
                provider=self.provider_name,
                message=f"anthropic connection error: {type(exc).__name__}",
            ) from exc

        if resp.status_code != 200:
            raise ProviderError(
                classify_http_status(resp.status_code),
                provider=self.provider_name,
                status=resp.status_code,
                retry_after=parse_retry_after(resp.headers),
                message=safe_error_snippet(resp, self._api_key),
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                "server_error",
                provider=self.provider_name,
                status=resp.status_code,
                message="anthropic returned invalid JSON",
            ) from exc

        return self._to_openai_response(data, model)

    async def stream(
        self,
        request: dict[str, Any],
        model: ModelConfig,
    ) -> AsyncIterator[StreamChunk]:
        """Send a request and yield Anthropic's events as OpenAI-style chunks.

        How each event is handled:
            message_start        Remember the ID, model and input token count.
            content_block_start  For a tool call, send its ID and name.
            content_block_delta  Send a piece of text or of a tool's arguments.
            message_delta        Remember the output token count and send the finish reason.
            message_stop         Send the token usage and finish.
            error                Raise ProviderError.
            anything else        Ignore, including ping and thinking.

        Tool calls are renumbered from 0, because Anthropic's numbering also counts text
        blocks. Time limits are the same as in the OpenAI-compatible adapter: 10 seconds to
        the first content, 20 between later lines, and 90 in total.

        Raises:
            ProviderError: On a timeout, connection failure, error status, malformed data or
                a stream that ends without ``message_stop``.
        """
        payload = self.build_payload(request, model, stream=True)
        url = f"{self._base_url}/v1/messages"

        # Single absolute first-token deadline: pings, message_start, and thinking never reset it.
        now = time.monotonic()
        first_timeout = (
            self._first_token_timeout_s
            if self._first_token_timeout_s is not None
            else FIRST_TOKEN_TIMEOUT_S
        )
        first_token_deadline = now + first_timeout
        total_deadline = now + TOTAL_TIMEOUT_S

        try:
            async with asyncio.timeout(max(0.001, first_token_deadline - time.monotonic())):
                stream_ctx = self._client.stream(
                    "POST", url, headers=self._headers(), json=payload
                )
                resp = await stream_ctx.__aenter__()
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise ProviderError(
                "timeout",
                provider=self.provider_name,
                message="anthropic timed out before first token",
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                "connection",
                provider=self.provider_name,
                message=f"anthropic connection error: {type(exc).__name__}",
            ) from exc

        try:
            if resp.status_code != 200:
                await resp.aread()
                raise ProviderError(
                    classify_http_status(resp.status_code),
                    provider=self.provider_name,
                    status=resp.status_code,
                    retry_after=parse_retry_after(resp.headers),
                    message=safe_error_snippet(resp, self._api_key),
                )

            created = int(time.time())
            completion_id = f"chatcmpl-{int(time.time() * 1000)}"
            model_name = model.id
            input_tokens = 0
            output_tokens = 0
            # Number tool calls from 0, separately from Anthropic's content block index.
            next_tool_call_idx = 0
            block_to_tool_idx: dict[int, int] = {}
            sent_role = False
            got_first_content = False
            saw_message_stop = False
            current_event: str | None = None

            def make_chunk(
                delta: dict[str, Any],
                finish_reason: str | None = None,
            ) -> dict[str, Any]:
                """Wrap a piece of the answer in OpenAI's chunk format."""
                return {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": finish_reason,
                        }
                    ],
                }

            lines = resp.aiter_lines()
            while True:
                now = time.monotonic()
                remaining_total = total_deadline - now
                if remaining_total <= 0:
                    raise ProviderError(
                        "timeout",
                        provider=self.provider_name,
                        message="anthropic exceeded total stream timeout",
                    )
                if not got_first_content:
                    remaining_first = first_token_deadline - now
                    if remaining_first <= 0:
                        raise ProviderError(
                            "timeout",
                            provider=self.provider_name,
                            message="anthropic timed out before first token",
                        )
                    step_timeout = min(remaining_total, remaining_first)
                else:
                    step_timeout = min(remaining_total, BETWEEN_CHUNKS_TIMEOUT_S)

                try:
                    async with asyncio.timeout(step_timeout):
                        line = await anext(lines)
                except StopAsyncIteration:
                    break
                except (TimeoutError, httpx.TimeoutException) as exc:
                    raise ProviderError(
                        "timeout",
                        provider=self.provider_name,
                        message="anthropic stream timed out",
                    ) from exc
                except httpx.HTTPError as exc:
                    raise ProviderError(
                        "connection",
                        provider=self.provider_name,
                        message=f"anthropic stream connection error: {type(exc).__name__}",
                    ) from exc

                if not line:
                    current_event = None
                    continue
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue

                raw_data = line[5:].strip()
                if not raw_data:
                    continue

                try:
                    event = json.loads(raw_data)
                except ValueError as exc:
                    raise ProviderError(
                        "stream_error",
                        provider=self.provider_name,
                        message="anthropic sent malformed SSE JSON",
                    ) from exc

                if not isinstance(event, dict):
                    raise ProviderError(
                        "stream_error",
                        provider=self.provider_name,
                        message="anthropic sent non-object SSE event",
                    )

                etype = event.get("type") or current_event

                if etype == "error":
                    err_obj = event.get("error") or {}
                    err_msg = (
                        err_obj.get("message", "Mid-stream Anthropic error")
                        if isinstance(err_obj, dict)
                        else str(err_obj)
                    )
                    raise ProviderError(
                        "stream_error",
                        provider=self.provider_name,
                        message=err_msg[:200],
                    )

                if etype == "message_start":
                    msg = event.get("message")
                    if not isinstance(msg, dict):
                        raise ProviderError(
                            "stream_error",
                            provider=self.provider_name,
                            message="anthropic sent malformed message_start event",
                        )
                    completion_id = msg.get("id") or completion_id
                    model_name = msg.get("model") or model_name
                    raw_usage = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
                    input_tokens = int(raw_usage.get("input_tokens") or 0)
                    continue

                if etype == "content_block_start":
                    block = event.get("content_block")
                    if not isinstance(block, dict):
                        raise ProviderError(
                            "stream_error",
                            provider=self.provider_name,
                            message="anthropic sent malformed content_block_start event",
                        )
                    if block.get("type") == "tool_use":
                        block_idx = int(event.get("index", 0))
                        tc_idx = next_tool_call_idx
                        next_tool_call_idx += 1
                        block_to_tool_idx[block_idx] = tc_idx

                        delta: dict[str, Any] = {
                            "tool_calls": [
                                {
                                    "index": tc_idx,
                                    "id": str(block.get("id") or ""),
                                    "type": "function",
                                    "function": {
                                        "name": str(block.get("name") or ""),
                                        "arguments": "",
                                    },
                                }
                            ]
                        }
                        if not sent_role:
                            delta["role"] = "assistant"
                            sent_role = True
                        chunk = StreamChunk(data=make_chunk(delta))
                        if chunk_has_content(chunk):
                            got_first_content = True
                        yield chunk
                    # Ignore thinking, text start, and unknown blocks.
                    continue

                if etype == "content_block_delta":
                    delta_obj = event.get("delta")
                    if not isinstance(delta_obj, dict):
                        raise ProviderError(
                            "stream_error",
                            provider=self.provider_name,
                            message="anthropic sent malformed content_block_delta event",
                        )
                    dtype = delta_obj.get("type")
                    if dtype == "text_delta":
                        text = str(delta_obj.get("text") or "")
                        delta = {"content": text}
                        if not sent_role:
                            delta["role"] = "assistant"
                            sent_role = True
                        chunk = StreamChunk(data=make_chunk(delta))
                        if chunk_has_content(chunk):
                            got_first_content = True
                        yield chunk
                    elif dtype == "input_json_delta":
                        block_idx = int(event.get("index", 0))
                        tc_idx = block_to_tool_idx.get(block_idx)
                        if tc_idx is not None:
                            partial = str(delta_obj.get("partial_json") or "")
                            chunk = StreamChunk(
                                data=make_chunk(
                                    {
                                        "tool_calls": [
                                            {
                                                "index": tc_idx,
                                                "function": {"arguments": partial},
                                            }
                                        ]
                                    }
                                )
                            )
                            if chunk_has_content(chunk):
                                got_first_content = True
                            yield chunk
                    # Ignore thinking_delta, signature_delta, and unknown deltas.
                    continue

                if etype == "message_delta":
                    raw_usage = event.get("usage") if isinstance(event.get("usage"), dict) else {}
                    if "output_tokens" in raw_usage:
                        output_tokens = int(raw_usage["output_tokens"] or 0)
                    delta_obj = event.get("delta") if isinstance(event.get("delta"), dict) else {}
                    stop_reason = delta_obj.get("stop_reason")
                    finish_reason = map_stop_reason(stop_reason)
                    chunk = StreamChunk(data=make_chunk({}, finish_reason=finish_reason))
                    if chunk_has_content(chunk):
                        got_first_content = True
                    yield chunk
                    continue

                if etype == "message_stop":
                    saw_message_stop = True
                    usage = Usage(
                        prompt_tokens=input_tokens,
                        completion_tokens=output_tokens,
                        total_tokens=input_tokens + output_tokens,
                    )
                    usage_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": usage.prompt_tokens,
                            "completion_tokens": usage.completion_tokens,
                            "total_tokens": usage.total_tokens,
                        },
                    }
                    yield StreamChunk(data=usage_chunk, is_usage_only=True, usage=usage)
                    break

                # Ignore ping, content_block_stop, and any unknown event types.

            if not saw_message_stop:
                raise ProviderError(
                    "stream_error",
                    provider=self.provider_name,
                    message="anthropic stream ended without message_stop",
                )
        finally:
            # Always close the upstream HTTP stream, including on client disconnect.
            await stream_ctx.__aexit__(None, None, None)
