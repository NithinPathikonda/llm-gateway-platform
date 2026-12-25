# Tomato AI Platform

One API for calling many LLM providers. Apps send OpenAI-style requests to this gateway, and it authenticates them, chooses a model, calls Gemini, Groq, Anthropic or OpenRouter, and returns the answer in OpenAI's format.

> **Status: in progress.** The gateway API, routing/fallback, rate limits/budgets, guardrails (PII redaction, blocked topics, JSON schema repair), and semantic cache are built and unit tested, with semantic cache verified locally in Docker Compose; not yet deployed publicly. Tracing, prompts/evals, and the refund agent are planned. [CHECKLIST.md](CHECKLIST.md) has the exact status.

## What works today

- `POST /v1/chat/completions`, plain and streaming, including tool calls
- `GET /v1/models` and `GET /v1/cache/stats`
- Team API keys, stored only as hashes, with cached per-team routes
- Adapters for OpenAI-compatible providers (Gemini, Groq, OpenRouter) and Anthropic's native API
- Routing (`cheapest`, `fastest`, `best`), retries with jitter, fallback, atomic Lua circuit breaker, and `X-Tomato-Chaos`
- Per-key RPM sliding-window rate limits, atomic IST monthly rupee/token budgets with read-only pre-check and reserve/settle, exact `Decimal` micro-rupee accounting, daily cap on paid providers (`PLATFORM_DAILY_CAP_INR`), and in-memory backup limits when Redis is unavailable
- Guardrails: linear-time PII redaction (`[EMAIL]`, `[PAN]`, `[AADHAAR]`, `[PHONE]`, including Devanagari/full-width digits) across messages, tool arguments/descriptions, `response_format` text, and process-wide logs; blocked-topic enforcement (English/Hindi whole-word match + free-tier LLM classifier with 1-hour Redis verdict cache); JSON schema validation (`json_schema` / `json_object`) with code-fence stripping, upfront `$ref` safety, Groq `json_validate_failed` handling, buffered streaming replay, and one budgeted repair retry
- Semantic cache: fast exact-match Redis shortcut plus a three-step semantic pipeline in Postgres `pgvector` (`gemini-embedding-2`, 768 dims, candidate threshold `0.90` -> deterministic word/number/ID/negation/antonym checks -> temperature-0 free-tier LLM equivalence check), strict per-team and `scope_hash` isolation, bypass rules (PII, tools, chaos, `X-Tomato-Cache: bypass`, multi-turn, non-text, English/Hindi time words), cross-mode JSON/SSE replay, refusal/cutoff/PII store guards, background writes with expired-row cleanup, and per-team hit-rate stats at `GET /v1/cache/stats`
- Bounded Postgres checkouts (`db_connection`) across auth, budgets, cache, eval hooks, and `/healthz` that terminate timed-out or broken sockets before pool release so a frozen Postgres server never hangs requests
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
6. [gateway/budget.py](gateway/budget.py) runs a read-only budget pre-check (rejecting teams already at their limit even if the answer is cached), then [gateway/cache.py](gateway/cache.py) runs exact-match Redis lookup followed by the three-step semantic check via [gateway/embeddings.py](gateway/embeddings.py) and [gateway/classifier.py](gateway/classifier.py). Hits return immediately (JSON or SSE) at zero team cost.
7. On a miss or bypass, [gateway/router.py](gateway/router.py) orders candidate models and [gateway/budget.py](gateway/budget.py) reserves team budget before calling upstream.
8. [gateway/execution.py](gateway/execution.py) calls adapters in [gateway/providers/](gateway/providers/) with retries, [gateway/breaker.py](gateway/breaker.py) circuit breakers, chaos handling, and fallback within one 90-second deadline.
9. If a JSON schema was requested, [gateway/guardrails/schema.py](gateway/guardrails/schema.py) validates the answer and makes at most one budgeted repair call before returning JSON or replaying SSE.
10. [gateway/budget.py](gateway/budget.py) settles exact spend in `finally`, and [gateway/cache.py](gateway/cache.py) stores eligible complete answers and updates per-team stats in background tasks.

## Where things are

| Path | What it does |
|---|---|
| [gateway/](gateway/) | Public service: auth, rate limits, budgets, semantic cache, embeddings client, routing, circuit breakers, chat pipeline, `/api/*` proxy |
| [gateway/guardrails/](gateway/guardrails/) | PII redaction, blocked-topic classification, and JSON schema validation/repair |
| [gateway/providers/](gateway/providers/) | One adapter per provider API style, plus an in-memory mock for tests |
| [control/](control/) | Internal service; currently serves the evaluation hooks |
| [shared/](shared/) | Settings, Postgres/Redis clients, error format, PII text/log filter, Lua scripts, and `models.yaml` |
| [migrations/](migrations/) | Numbered plain SQL files and their runner |
| [scripts/](scripts/) | Manual checks that call real providers |
| [tests/unit/](tests/unit/) | Automated tests using fakes only (no network, Postgres, or Redis needed) |

**New here?** Read [gateway/app.py](gateway/app.py), [gateway/pipeline.py](gateway/pipeline.py), [gateway/execution.py](gateway/execution.py), [gateway/cache.py](gateway/cache.py), [gateway/providers/base.py](gateway/providers/base.py), then [gateway/guardrails/pii.py](gateway/guardrails/pii.py).

## How the semantic cache prevents wrong answers

Embedding similarity alone is not safe enough for customer traffic: two questions like *"Do you deliver in Pune?"* and *"Do you deliver in Nagpur?"*, or *"Does this wrap contain nuts?"* and *"Does this wrap contain gluten?"*, share almost identical sentence structure and score above `0.94` cosine similarity even though reusing the answer is wrong or dangerous.

After checking for an exact normalized question match in Redis (which needs no embedding and no model call), [gateway/cache.py](gateway/cache.py) verifies non-exact matches in three steps, always scoped to the same `team_id`, `scope_hash` (model, route policy, allowed models, system prompt, JSON schema, and sampling settings), and non-expired rows:

1. **Vector candidate search (`similarity >= 0.90`, 1.5 s cap with embedding):** Embed the question with `gemini-embedding-2` (768 dimensions) and pull the 5 closest rows from Postgres. `0.90` is wide enough to catch genuine English, Hindi, and Hinglish paraphrases without missing half of them.
2. **Fast word and number check:** Before spending any LLM call, discard any candidate whose numbers, number words (`5` vs `15`, `first` vs `second`), order/ticket IDs (`TOM-1001` vs `TOM-1002`), negations (`not`, `never`, `without`, `nahi`, `mat`, `नहीं`), or opposite words (`cancel`/`confirm`, `enable`/`disable`, `before`/`after`, `veg`/`non-veg`) differ from the incoming question.
3. **Final free-model equivalence check (2.0 s cap, at most once per request):** Take only the single best candidate that passed steps 1 and 2, send both questions as JSON data (never as instructions) at `temperature: 0` to a free-tier model with `quality_rank` 2 or higher (the smallest model accepted swapped names such as Diwali/Holi) via [gateway/classifier.py](gateway/classifier.py), and ask whether one answer serves both. Only a clear `YES` returns a `HIT`; `NO`, an unclear reply, a rate limit, a timeout, or having no free model configured safely falls back to a `MISS`.

When a paraphrase is accepted by step 3, it is also saved as an exact match in Redis using the **original** cached answer's remaining TTL, so repeats of that paraphrase return in a few milliseconds without re-embedding or re-checking, and expire together with the original answer. Refusals (English, Hindi, Hinglish), cut-off answers, errors, abandoned streams, tool calls, and answers containing PII are never stored.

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
