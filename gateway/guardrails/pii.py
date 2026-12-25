"""Request-level PII redaction for OpenAI-style chat completion payloads.

Called by ``gateway/pipeline.py`` right after rate-limit and client-schema checks, and
before blocked-topic checks, token estimation, budget reservation, or provider calls.

Covers string content, text content parts, system/developer text, message names, tool
results, tool-call JSON arguments, tool descriptions, and ``response_format`` text, while
preserving tool_call IDs, tool names, roles, schema keys, thought signatures, and image
data. Always returns a copy so the caller's original object is never mutated.
"""

from __future__ import annotations

import copy
import json
from typing import Any

from shared.pii import (
    PIIRedactionFilter,
    install_pii_logging_filter,
    redact_text,
    redact_text_with_flag,
)

__all__ = [
    "PIIRedactionFilter",
    "install_pii_logging_filter",
    "redact_request",
    "redact_text",
    "redact_text_with_flag",
]

_HANDLED_MESSAGE_KEYS: frozenset[str] = frozenset(
    {"role", "content", "name", "tool_calls", "tool_call_id", "extra_content"}
)

# Schema/metadata text fields whose string values may contain human prose/PII.
# Schema keys, types, property names, and $refs are never touched.
_SCHEMA_TEXT_KEYS: frozenset[str] = frozenset({"description", "title"})


def _redact_json_value(value: Any) -> tuple[Any, bool]:
    """Recursively redact PII inside parsed JSON tool-call arguments.

    Keys and string values are redacted; integer values that match PII
    (such as a 10-digit Indian phone number or 12-digit Aadhaar) become the redacted
    placeholder string (e.g. ``"[PHONE]"``). Booleans and floats are kept as-is.
    """
    if isinstance(value, str):
        return redact_text_with_flag(value)
    if isinstance(value, bool):
        return value, False
    if isinstance(value, int):
        redacted, changed = redact_text_with_flag(str(value))
        return (redacted, True) if changed else (value, False)
    if isinstance(value, list):
        changed = False
        out_list: list[Any] = []
        for item in value:
            new_item, item_changed = _redact_json_value(item)
            out_list.append(new_item)
            if item_changed:
                changed = True
        return out_list, changed
    if isinstance(value, dict):
        changed = False
        out_dict: dict[str, Any] = {}
        for k, v in value.items():
            new_v, v_changed = _redact_json_value(v)
            new_k, k_changed = redact_text_with_flag(k)
            out_dict[new_k] = new_v
            if v_changed or k_changed:
                changed = True
        return out_dict, changed
    return value, False


def _redact_tool_arguments(raw_args: str) -> tuple[str, bool]:
    """Parse tool-call JSON arguments, redact values, and re-serialize valid JSON.

    If ``raw_args`` is not valid JSON, fall back to plain-text redaction.
    """
    try:
        parsed = json.loads(raw_args)
    except (ValueError, RecursionError):
        return redact_text_with_flag(raw_args)

    redacted_obj, changed = _redact_json_value(parsed)
    if not changed:
        return raw_args, False
    return json.dumps(redacted_obj, ensure_ascii=False), True


def _redact_content_parts(parts: list[Any]) -> tuple[list[Any], bool]:
    """Redact text content parts while leaving image_url / binary media untouched."""
    changed = False
    new_parts: list[Any] = []
    for part in parts:
        if isinstance(part, dict):
            new_part = copy.deepcopy(part)
            part_type = new_part.get("type")
            if part_type == "text" or ("text" in new_part and part_type != "image_url"):
                if isinstance(new_part.get("text"), str):
                    new_text, text_changed = redact_text_with_flag(new_part["text"])
                    new_part["text"] = new_text
                    if text_changed:
                        changed = True
            new_parts.append(new_part)
        elif isinstance(part, str):
            new_s, s_changed = redact_text_with_flag(part)
            new_parts.append(new_s)
            if s_changed:
                changed = True
        else:
            new_parts.append(copy.deepcopy(part))
    return new_parts, changed


def _redact_message(msg: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Redact one chat message without touching role, tool_call ids, names, or thought signatures."""
    changed = False
    new_msg = copy.deepcopy(msg)

    content = new_msg.get("content")
    if isinstance(content, str):
        new_content, c_changed = redact_text_with_flag(content)
        new_msg["content"] = new_content
        changed = changed or c_changed
    elif isinstance(content, list):
        new_parts, p_changed = _redact_content_parts(content)
        new_msg["content"] = new_parts
        changed = changed or p_changed

    if isinstance(new_msg.get("name"), str):
        new_name, n_changed = redact_text_with_flag(new_msg["name"])
        new_msg["name"] = new_name
        changed = changed or n_changed

    tool_calls = new_msg.get("tool_calls")
    if isinstance(tool_calls, list):
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            # Keep tc["id"], tc["type"], tc["extra_content"] (thought signatures), and fn["name"].
            fn = tc.get("function")
            if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                new_args, a_changed = _redact_tool_arguments(fn["arguments"])
                fn["arguments"] = new_args
                changed = changed or a_changed

    # Clients may send fields we do not know, and those are forwarded too.
    for key in new_msg.keys() - _HANDLED_MESSAGE_KEYS:
        new_msg[key], other_changed = _redact_json_value(new_msg[key])
        changed = changed or other_changed

    return new_msg, changed


def _redact_schema_metadata(node: Any) -> tuple[Any, bool]:
    """Redact prose in JSON schema ``description``/``title``/``examples`` without altering keys."""
    if isinstance(node, dict):
        changed = False
        out: dict[str, Any] = {}
        for key, val in node.items():
            if key in _SCHEMA_TEXT_KEYS and isinstance(val, str):
                new_val, v_changed = redact_text_with_flag(val)
                out[key] = new_val
                changed = changed or v_changed
            elif key == "examples" and isinstance(val, list):
                new_ex, ex_changed = _redact_json_value(val)
                out[key] = new_ex
                changed = changed or ex_changed
            elif isinstance(val, (dict, list)):
                new_val, v_changed = _redact_schema_metadata(val)
                out[key] = new_val
                changed = changed or v_changed
            else:
                out[key] = val
        return out, changed
    if isinstance(node, list):
        changed = False
        out_list: list[Any] = []
        for item in node:
            new_item, i_changed = _redact_schema_metadata(item)
            out_list.append(new_item)
            changed = changed or i_changed
        return out_list, changed
    return node, False


def _redact_tools(tools: list[Any]) -> tuple[list[Any], bool]:
    """Redact tool descriptions and parameter schema descriptions; preserve tool names and keys."""
    changed = False
    out_tools: list[Any] = []
    for tool in tools:
        new_tool = copy.deepcopy(tool)
        if isinstance(new_tool, dict):
            if isinstance(new_tool.get("description"), str):
                new_desc, d_changed = redact_text_with_flag(new_tool["description"])
                new_tool["description"] = new_desc
                changed = changed or d_changed
            fn = new_tool.get("function")
            if isinstance(fn, dict):
                if isinstance(fn.get("description"), str):
                    new_desc, d_changed = redact_text_with_flag(fn["description"])
                    fn["description"] = new_desc
                    changed = changed or d_changed
                if isinstance(fn.get("parameters"), dict):
                    new_params, p_changed = _redact_schema_metadata(fn["parameters"])
                    fn["parameters"] = new_params
                    changed = changed or p_changed
        out_tools.append(new_tool)
    return out_tools, changed


def _redact_response_format(response_format: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Redact prose text inside ``response_format`` while preserving schema keys and names."""
    changed = False
    new_rf = copy.deepcopy(response_format)

    if isinstance(new_rf.get("description"), str):
        new_desc, d_changed = redact_text_with_flag(new_rf["description"])
        new_rf["description"] = new_desc
        changed = changed or d_changed

    json_schema = new_rf.get("json_schema")
    if isinstance(json_schema, dict):
        if isinstance(json_schema.get("description"), str):
            new_desc, d_changed = redact_text_with_flag(json_schema["description"])
            json_schema["description"] = new_desc
            changed = changed or d_changed
        if isinstance(json_schema.get("schema"), dict):
            new_schema, s_changed = _redact_schema_metadata(json_schema["schema"])
            json_schema["schema"] = new_schema
            changed = changed or s_changed

    return new_rf, changed


def redact_request(request_dict: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Return ``(redacted_copy, pii_redacted)`` without mutating ``request_dict``."""
    redacted = copy.deepcopy(request_dict)
    changed = False

    messages = redacted.get("messages")
    if isinstance(messages, list):
        new_messages: list[Any] = []
        for msg in messages:
            if isinstance(msg, dict):
                new_msg, m_changed = _redact_message(msg)
                new_messages.append(new_msg)
                changed = changed or m_changed
            else:
                new_messages.append(msg)
        redacted["messages"] = new_messages

    if redacted.get("stop") is not None:
        redacted["stop"], s_changed = _redact_json_value(redacted["stop"])
        changed = changed or s_changed

    tools = redacted.get("tools")
    if isinstance(tools, list):
        new_tools, t_changed = _redact_tools(tools)
        redacted["tools"] = new_tools
        changed = changed or t_changed

    response_format = redacted.get("response_format")
    if isinstance(response_format, dict):
        new_rf, rf_changed = _redact_response_format(response_format)
        redacted["response_format"] = new_rf
        changed = changed or rf_changed

    return redacted, changed
