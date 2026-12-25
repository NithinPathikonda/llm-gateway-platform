# Tomato AI Platform

One API for calling many LLM providers. Apps send OpenAI-style requests to this gateway, and it authenticates them, chooses a model, calls Gemini, Groq, Anthropic or OpenRouter, and returns the answer in OpenAI's format.

> **Status: in progress.** The gateway API, routing/fallback, rate limits/budgets, and guardrails (PII redaction, blocked topics, JSON schema repair) are built and unit tested, but not yet confirmed against live providers or deployed. Semantic caching, tracing, evals and the refund agent are planned. [CHECKLIST.md](CHECKLIST.md) has the exact status.

## What works today

- `POST /v1/chat/completions`, plain and streaming, including tool calls
- `GET /v1/models`
- Team API keys, stored only as hashes, with cached per-team routes
- Adapters for OpenAI-compatible providers (Gemini, Groq, OpenRouter) and Anthropic's native API
- Routing (`cheapest`, `fastest`, `best`), retries with jitter, fallback, atomic Lua circuit breaker, and `X-Tomato-Chaos`
- Per-key RPM sliding-window rate limits, atomic IST monthly rupee/token budgets with reserve/settle, exact `Decimal` micro-rupee accounting, daily cap on paid providers (`PLATFORM_DAILY_CAP_INR`), and in-memory backup limits when Redis is unavailable
- Guardrails: linear-time PII redaction (`[EMAIL]`, `[PAN]`, `[AADHAAR]`, `[PHONE]`, including Devanagari/full-width digits) across messages, tool arguments/descriptions, `response_format` text, and process-wide logs; blocked-topic enforcement (English/Hindi whole-word match + free-tier LLM classifier with 1-hour Redis verdict cache); JSON schema validation (`json_schema` / `json_object`) with code-fence stripping, upfront `$ref` safety, Groq `json_validate_failed` handling, buffered streaming replay, and one budgeted repair retry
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

1. [gateway/app.py](gateway/app.py) receives the request and [gateway/auth.py](gateway/auth.py) authenticates the Bearer API key.
2. [gateway/limits.py](gateway/limits.py) enforces per-key RPM rate limits.
3. [gateway/guardrails/schema.py](gateway/guardrails/schema.py) validates any client JSON schema upfront.
4. [gateway/guardrails/pii.py](gateway/guardrails/pii.py) redacts PII from the request; everything after this uses only the redacted copy.
5. [gateway/guardrails/topics.py](gateway/guardrails/topics.py) checks blocked topics (English/Hindi keywords, then free-tier classifier with a 1-hour Redis cache).
6. [gateway/router.py](gateway/router.py) orders candidate models and [gateway/budget.py](gateway/budget.py) reserves team budget before calling upstream.
7. [gateway/execution.py](gateway/execution.py) calls adapters in [gateway/providers/](gateway/providers/) with retries, [gateway/breaker.py](gateway/breaker.py) circuit breakers, chaos handling, and fallback within one 90-second deadline.
8. If a JSON schema was requested, [gateway/guardrails/schema.py](gateway/guardrails/schema.py) validates the answer and makes at most one budgeted repair call before returning JSON or replaying SSE.
9. [gateway/budget.py](gateway/budget.py) settles exact spend in `finally`.

## Where things are

| Path | What it does |
|---|---|
| [gateway/](gateway/) | Public service: auth, rate limits, budgets, routing, circuit breakers, chat pipeline, `/api/*` proxy |
| [gateway/guardrails/](gateway/guardrails/) | PII redaction, blocked-topic classification, and JSON schema validation/repair |
| [gateway/providers/](gateway/providers/) | One adapter per provider API style, plus an in-memory mock for tests |
| [control/](control/) | Internal service; currently serves the evaluation hooks |
| [shared/](shared/) | Settings, Postgres/Redis clients, error format, PII text/log filter, Lua scripts, and `models.yaml` |
| [migrations/](migrations/) | Numbered plain SQL files and their runner |
| [scripts/](scripts/) | Manual checks that call real providers |
| [tests/unit/](tests/unit/) | Automated tests using fakes only (no network, Postgres, or Redis needed) |

**New here?** Read [gateway/app.py](gateway/app.py), [gateway/pipeline.py](gateway/pipeline.py), [gateway/execution.py](gateway/execution.py), [gateway/providers/base.py](gateway/providers/base.py), then [gateway/guardrails/pii.py](gateway/guardrails/pii.py).

## Run it locally

You only need Docker.

```bash
cp .env.example .env    # add at least one provider key and set EVAL_HOOKS_ENABLED=true
docker compose up -d --build
```

This starts Postgres, Redis, the gateway and the control service, and creates the database tables. The gateway is at `http://localhost:8000`.

To run the code outside Docker while developing, you also need Python 3.15 and [uv](https://docs.astral.sh/uv/). Stop the two containers first, because they use the same ports:

```bash
docker compose stop gateway control
uv sync
uv run python -m migrations.runner
```

Then start each service in its own terminal:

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
