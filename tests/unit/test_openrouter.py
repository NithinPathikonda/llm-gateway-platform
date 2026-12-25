"""OpenRouter is an optional free provider that must not affect the other three."""

from __future__ import annotations

import json

import httpx
import pytest

from gateway.auth import RouteConfig
from gateway.pipeline import build_provider_adapters, select_model_and_adapter
from gateway.router import build_candidate_order
from scripts.check_providers import format_results, run_checks
from shared.config import Settings
from shared.models import get_model_registry

FAKE_KEY = "sk-or-test-secret-key-444"


def _settings(**keys: str) -> Settings:
    blank = {
        "gemini_api_key": "",
        "groq_api_key": "",
        "anthropic_api_key": "",
        "openrouter_api_key": "",
    }
    return Settings(_env_file=None, **{**blank, **keys})


@pytest.mark.asyncio
async def test_openrouter_is_the_last_resort_and_only_when_its_key_is_set() -> None:
    registry = get_model_registry()
    async with httpx.AsyncClient() as client:
        without = _settings(gemini_api_key="g")
        model, _ = select_model_and_adapter(
            "auto", registry, build_provider_adapters(without, registry, client)
        )
        assert model.id == "gemini-3.5-flash-lite"
        assert without.configured_providers() == ["gemini"]

        with_key = _settings(gemini_api_key="g", openrouter_api_key=FAKE_KEY)
        adapters = build_provider_adapters(with_key, registry, client)
        model, _ = select_model_and_adapter("auto", registry, adapters)
        assert model.id == "gemini-3.5-flash-lite"
        for policy in ("cheapest", "fastest", "best"):
            route = RouteConfig(id=1, name="default", policy=policy, allowed_models=None)
            order = [m.id for m in build_candidate_order(route, None, registry)]
            assert order[-1] == "openrouter/free", policy
        named = registry.get_model("openrouter/free")
        assert build_candidate_order(route, named, registry)[0] is named
        # A model requested by name still goes to its own provider.
        model, _ = select_model_and_adapter("gemini-3.5-flash-lite", registry, adapters)
        assert model.provider == "gemini"
        assert with_key.configured_providers() == ["gemini", "openrouter"]


@pytest.mark.asyncio
async def test_openrouter_request_and_keepalive_comments_in_stream() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        chunk = {"choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": "stop"}]}
        body = f": OPENROUTER PROCESSING\n\ndata: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, text=body)

    registry = get_model_registry()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        settings = _settings(openrouter_api_key=FAKE_KEY)
        model, adapter = select_model_and_adapter(
            "auto", registry, build_provider_adapters(settings, registry, client)
        )
        request = {"messages": [{"role": "user", "content": "hi"}]}
        chunks = [chunk async for chunk in adapter.stream(request, model)]

    assert [c.data["choices"][0]["delta"]["content"] for c in chunks] == ["OK"]
    assert str(seen[0].url) == "https://openrouter.ai/api/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {FAKE_KEY}"
    assert json.loads(seen[0].content)["model"] == "openrouter/free"


@pytest.mark.asyncio
async def test_provider_check_reports_openrouter_error_without_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": f"limit hit for {FAKE_KEY}"}})

    results = await run_checks(
        _settings(openrouter_api_key=FAKE_KEY), transport=httpx.MockTransport(handler)
    )
    output = format_results(results)
    assert "openrouter (chat): HTTP 429: limit hit" in output
    assert FAKE_KEY not in output
