"""Checks a running gateway with the official OpenAI Python SDK.

For each configured provider it tests a plain answer, a streamed answer, a full tool
call round trip and a streamed tool call. Uses real quota. API keys are never printed.

The gateway needs EVAL_HOOKS_ENABLED=true. Set TOMATO_API_KEY to reuse an existing key
instead of creating a new test team.

Usage:
    GATEWAY_URL=http://localhost:8000 uv run python scripts/check_sdk.py

Exit codes: 0 all passed, 1 at least one failed, 2 no providers configured.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import httpx
from openai import OpenAI

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MAX_TOKENS = 512

PROVIDER_TEST_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash-lite",
    "groq": "openai/gpt-oss-20b",
    "anthropic": "claude-haiku-5-5",
    "openrouter": "openrouter/free",
}

ORDER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Look up the status of a Tomato food delivery order by order code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_code": {"type": "string", "description": "Order code like TOM-1001"},
                },
                "required": ["order_code"],
            },
        },
    }
]


def _bootstrap_gateway(gateway_url: str) -> tuple[str, list[str]]:
    """Return an API key and the list of configured providers from the eval hooks."""
    with httpx.Client(base_url=gateway_url, timeout=15.0) as http:
        prov_resp = http.get("/api/eval/providers")
        prov_resp.raise_for_status()
        providers: list[str] = prov_resp.json()["providers"]

        api_key = os.environ.get("TOMATO_API_KEY")
        if not api_key:
            team_resp = http.post("/api/eval/team")
            team_resp.raise_for_status()
            api_key = team_resp.json()["api_key"]

    return api_key, providers


def _check_plain(client: OpenAI, model: str) -> None:
    """Check that a normal request returns some text."""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Reply with the single word OK."}],
        max_tokens=MAX_TOKENS,
    )
    text = (resp.choices[0].message.content or "").strip()
    assert text, f"{model}: empty plain completion"
    print(f"  [OK] plain: {text[:60]!r}")


def _check_stream(client: OpenAI, model: str) -> None:
    """Check that a streamed request returns text and the token usage we asked for."""
    stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": "Count from 1 to 3 separated by spaces."}],
        max_tokens=MAX_TOKENS,
        stream=True,
        stream_options={"include_usage": True},
    )
    parts: list[str] = []
    saw_usage = False
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            parts.append(chunk.choices[0].delta.content)
        if chunk.usage is not None:
            saw_usage = True
    combined = "".join(parts).strip()
    assert combined, f"{model}: empty streamed completion"
    assert saw_usage, f"{model}: expected usage chunk when include_usage=True"
    print(f"  [OK] stream: {combined[:60]!r} (usage_chunk={saw_usage})")


def _check_tool_round_trip(client: OpenAI, model: str) -> None:
    """Check a full tool call: the model requests it, we return a result, it answers."""
    messages: list[dict] = [
        {
            "role": "user",
            "content": "Check the status of order TOM-1001 using get_order_status.",
        }
    ]
    first = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=ORDER_TOOLS,
        tool_choice="required",
        max_tokens=MAX_TOKENS,
    )
    assistant_msg = first.choices[0].message
    tool_calls = assistant_msg.tool_calls or []
    assert tool_calls, f"{model}: expected at least one tool call"

    tc = tool_calls[0]
    args = json.loads(tc.function.arguments or "{}")
    order_code = args.get("order_code", "TOM-1001")

    messages.append(
        {
            "role": "assistant",
            "content": assistant_msg.content,
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
            ],
        }
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": tc.id,
            "content": json.dumps({"order_code": order_code, "status": "delivered"}),
        }
    )

    second = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=ORDER_TOOLS,
        max_tokens=MAX_TOKENS,
    )
    final_text = (second.choices[0].message.content or "").strip()
    assert final_text, f"{model}: empty final response after tool result"
    print(f"  [OK] tool round trip ({tc.function.name}): {final_text[:60]!r}")


def _check_streamed_tool_call(client: OpenAI, model: str) -> None:
    """Check that a streamed tool call can be reassembled into valid JSON arguments."""
    stream = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "Call get_order_status for order TOM-1001.",
            }
        ],
        tools=ORDER_TOOLS,
        tool_choice="required",
        max_tokens=MAX_TOKENS,
        stream=True,
        stream_options={"include_usage": True},
    )
    names_by_idx: dict[int, str] = {}
    args_by_idx: dict[int, str] = {}
    saw_usage = False
    for chunk in stream:
        if chunk.usage is not None:
            saw_usage = True
        if not chunk.choices:
            continue
        for tc in chunk.choices[0].delta.tool_calls or []:
            idx = tc.index
            if tc.function and tc.function.name:
                names_by_idx[idx] = tc.function.name
            if tc.function and tc.function.arguments:
                args_by_idx[idx] = args_by_idx.get(idx, "") + tc.function.arguments

    assert 0 in names_by_idx, f"{model}: no streamed tool call received"
    parsed_args = json.loads(args_by_idx.get(0, "{}"))
    assert saw_usage, f"{model}: expected usage chunk on streamed tool call"
    print(f"  [OK] streamed tool call ({names_by_idx[0]}): {parsed_args}")


def main() -> int:
    """Test every provider and return the exit code. One failure does not stop the rest."""
    gateway_url = os.environ.get("GATEWAY_URL", "http://localhost:8000").rstrip("/")
    api_key, providers = _bootstrap_gateway(gateway_url)
    if not providers:
        print("No providers configured on gateway.")
        return 2

    client = OpenAI(base_url=f"{gateway_url}/v1", api_key=api_key, max_retries=0)
    failed = False
    for provider in providers:
        model = PROVIDER_TEST_MODELS.get(provider)
        if not model:
            continue
        print(f"Testing {provider} ({model})...")
        try:
            _check_plain(client, model)
            _check_stream(client, model)
            _check_tool_round_trip(client, model)
            _check_streamed_tool_call(client, model)
        except Exception as exc:  # noqa: BLE001
            print(f"  [FAIL] {provider}: {type(exc).__name__}: {exc}")
            failed = True

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
