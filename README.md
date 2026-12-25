# Tomato AI Platform

One API for calling many LLM providers. Apps send OpenAI-style requests to this gateway, and it authenticates them, chooses a model, calls Gemini, Groq, Anthropic or OpenRouter, and returns the answer in OpenAI's format.

> **Status: in progress.** The gateway API is built and unit tested, but not yet confirmed against live providers or deployed. Fallback, budgets, guardrails, caching, tracing, evals and the refund agent are planned. [CHECKLIST.md](CHECKLIST.md) has the exact status.

## What works today

- `POST /v1/chat/completions`, plain and streaming, including tool calls
- `GET /v1/models`
- Team API keys, stored only as hashes, with cached per-team routes
- Adapters for OpenAI-compatible providers (Gemini, Groq, OpenRouter) and Anthropic's native API
- Routing (`cheapest`, `fastest`, `best`), retries with jitter, fallback, atomic Lua circuit breaker, and `X-Tomato-Chaos`
- Per-key RPM sliding-window rate limits, atomic IST monthly rupee/token budgets with reserve/settle, exact `Decimal` micro-rupee accounting, daily cap on paid providers (`PLATFORM_DAILY_CAP_INR`), and in-memory backup limits when Redis is unavailable
- One consistent JSON error format
- Test hooks that create a team and an API key

## How a request flows

```mermaid
flowchart LR
    Client -->|/v1/*| Gateway
    Client -->|/api/*| Gateway
    Gateway -->|check API key| Redis[(Redis cache)]
    Gateway -->|key not cached| Postgres[(Postgres)]
    Gateway --> Adapter[Provider adapter]
    Adapter --> LLM[Gemini, Groq, Anthropic or OpenRouter]
    Gateway -->|forwards /api/*| Control[Control service]
    Control --> Postgres
```

For a chat request:

1. `gateway/app.py` receives it.
2. `gateway/auth.py` checks the API key.
3. `gateway/pipeline.py` chooses a model. An unknown name, or `auto`, uses the cheapest one available.
4. An adapter in `gateway/providers/` calls the provider and converts the answer to OpenAI's format.
5. `gateway/pipeline.py` returns JSON, or streams the answer as it arrives.

## Where things are

| Path | What it does |
|---|---|
| `gateway/` | Public service: authentication, chat requests, forwarding to control |
| `gateway/providers/` | One adapter per provider API style, plus a fake one for tests |
| `control/` | Internal service; currently the test hooks |
| `shared/` | Settings, database clients, error format and the model list |
| `migrations/` | Database tables as numbered SQL files, and the script that applies them |
| `scripts/` | Checks that call real providers |
| `tests/unit/` | Tests that need no network or database |

**New here?** Read `gateway/app.py`, `gateway/pipeline.py`, `gateway/providers/base.py`, then `gateway/providers/openai_compat.py`.

## Run it locally

You need Python 3.15, [uv](https://docs.astral.sh/uv/) and Docker.

```bash
cp .env.example .env    # add at least one provider key and set EVAL_HOOKS_ENABLED=true
uv sync
docker compose up -d postgres redis
uv run python -m migrations.runner
```

Start each service in its own terminal:

```bash
uv run uvicorn control.app:app --port 8001
uv run uvicorn gateway.app:app --port 8000
```

Create a test key:

```bash
curl -X POST http://localhost:8000/api/eval/team
```

Then use it in place of `YOUR_KEY`:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer YOUR_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Say hello"}]}'
```

If something fails, `curl http://localhost:8000/healthz` shows whether Postgres and Redis are reachable.

## Tests

```bash
uv run pytest -q
```

These two call real providers and use quota. The second needs both services running:

```bash
uv run python scripts/check_providers.py
uv run python scripts/check_sdk.py
```

## Deploy on Railway

1. Create a Redis service with a small volume.
2. Create the **gateway** service from this repo's `Dockerfile`, with a public domain.
3. Create the **control** service from the same `Dockerfile`, without a public domain. Set its start command to `sh -c "uv run --no-sync uvicorn control.app:app --host 0.0.0.0 --port 8001"`.
4. Set the variables listed in `.env.example` on both services. On the gateway, `CONTROL_URL` is `http://control.railway.internal:8001`.
5. Run the migrations once against the production database.
6. Open `/healthz` on the public domain. Both `postgres` and `redis` should be `ok`.
