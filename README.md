# Tomato AI Platform

One API for calling many LLM providers. Apps send OpenAI-style requests to this gateway, and it authenticates them, chooses a model, calls Gemini, Groq, Anthropic or OpenRouter, and returns the answer in OpenAI's format.

> **Status: in progress.** The gateway API, routing/fallback, rate limits/budgets, guardrails (PII redaction, blocked topics, JSON schema repair), semantic cache, async request tracing (`gateway` → Redis Stream → `worker` → Postgres), the `/admin` pages (dashboard, traces, teams, prompts and evals), and the `/agent` customer refund assistant are built, unit tested (197 passing tests), and verified end-to-end in local Docker Compose; not yet deployed publicly. An MCP server is planned. [CHECKLIST.md](CHECKLIST.md) has the exact status.

## What works today

- `POST /v1/chat/completions`, plain and streaming, including tool calls
- `GET /v1/models` and `GET /v1/cache/stats`
- Team API keys, stored only as hashes, with cached per-team routes
- Adapters for OpenAI-compatible providers (Gemini, Groq, OpenRouter) and Anthropic's native API
- Routing (`cheapest`, `fastest`, `best`), retries with jitter, fallback, atomic Lua circuit breaker, and `X-Tomato-Chaos`
- Per-key RPM sliding-window rate limits, atomic IST monthly rupee/token budgets with read-only pre-check and reserve/settle, exact `Decimal` micro-rupee accounting, daily cap on paid providers (`PLATFORM_DAILY_CAP_INR`), and in-memory backup limits when Redis is unavailable
- Guardrails: linear-time PII redaction (`[EMAIL]`, `[UPI]`, `[CARD]` with a checksum, `[PAN]`, `[AADHAAR]`, `[PHONE]`, including Devanagari/full-width digits) across messages, tool arguments/descriptions, `response_format` text, process-wide logs, and stored traces; blocked-topic enforcement (English/Hindi whole-word match + free-tier LLM classifier with 1-hour Redis verdict cache); JSON schema validation (`json_schema` / `json_object`) with code-fence stripping, upfront `$ref` safety, Groq `json_validate_failed` handling, buffered streaming replay, and one budgeted repair retry
- Semantic cache: fast exact-match Redis shortcut plus a three-step semantic pipeline in Postgres `pgvector` (`gemini-embedding-2`, 768 dims, candidate threshold `0.90` -> deterministic word/number/ID/negation/antonym checks -> temperature-0 free-tier LLM equivalence check), strict per-team and `scope_hash` isolation, bypass rules (PII, tools, chaos, `X-Tomato-Cache: bypass`, multi-turn, non-text, English/Hindi time words), cross-mode JSON/SSE replay, refusal/cutoff/PII store guards, background writes with expired-row cleanup, and per-team hit-rate stats at `GET /v1/cache/stats`
- Asynchronous tracing & worker: one `TraceRecorder` per authenticated chat request (`gateway/traces.py`) queued via `put_nowait` into a bounded 5,000-entry buffer, batched into Redis Stream `traces` (`MAXLEN ~ 10000`), and persisted by `worker/` via consumer group `trace_workers` (`ON CONFLICT (id) DO NOTHING`, `XAUTOCLAIM` crash recovery, deleted-FK fallback, zero idle DB queries so Neon can sleep)
- Control-plane login & observability dashboard (`/admin`, `/admin/traces`, `/admin/traces/{id}`): `admin` and `judge` logins with stdlib HMAC-SHA256 signed cookies, CSRF protection, proxy-safe per-role login rate limiting, strict CSP (`default-src 'none'`), and parameterised Postgres `percentile_cont` metrics (requests, p50/p95 latency, error rate, spend by team, cache hit rate, per-model stats, live circuit-breaker states, and dropped/skipped trace counts)
- Prompt registry (`/admin/prompts`): saved templates with `{{variables}}`, versions that never change, a line-by-line diff, and promotion that changes the next request without a deploy
- Evals (`/admin/evals`): run up to 200 answers in the background across prompt versions and models, then compare accuracy, time and cost. Fallback is off, so every result belongs to the model it names, and missing answers are never counted as wrong
- Team management (`/admin/teams`): create teams, issue and revoke keys, and change budgets, blocked topics, cache settings and routing. The `judge` login can change only teams it created, within small limits
- Reference customer refund agent (`/agent`, port 8002): custom 6-step / 60-second tool loop calling LLMs exclusively through the gateway (`/v1/chat/completions` with consistent `X-Tomato-Trace-Group`), deterministic Python refund policy inside a single `SELECT ... FOR UPDATE` Postgres transaction (< 24 hours, not already refunded, `Decimal` micro-rupees `0 < amount <= order_total`, `> ₹1,000` queued as `pending_review` instead of an instant refund), reply truth guard + live Postgres verification panel alongside every chat reply, Redis per-minute and per-day public quota protection (1,000-character message cap), expiring server-side sessions, and strict CSP (`default-src 'none'; script-src 'self'`)
- Bounded Postgres checkouts (`db_connection`) across auth, budgets, cache, worker, dashboard, eval hooks, and `/healthz`, plus dedicated cookie-free `httpx` clients for provider and control-proxy calls
- One consistent JSON error format (returning `X-Tomato-Trace-Id` on all post-auth errors)
- Test hooks that create a team and an API key

## How a request flows

```mermaid
flowchart LR
    Client -->|/v1/*| Gateway
    Client -->|/api/*, /admin*, /agent*| Gateway
    Gateway -->|limits, budgets, breakers, stream| Redis[(Redis)]
    Gateway -->|semantic cache & key miss| Postgres[(Postgres)]
    Gateway --> Adapter[Provider adapter]
    Adapter --> LLM[Gemini, Groq, Anthropic or OpenRouter]
    Redis -->|XREADGROUP traces| Worker[Trace worker]
    Worker -->|batch INSERT| Postgres
    Redis -->|eval_jobs| Worker
    Worker -->|eval questions| Gateway
    Gateway -->|cookie-free proxy| Control[Control service]
    Gateway -->|75 s cookie-free proxy| Agent[Refund agent]
    Agent -->|/v1/chat/completions + trace group| Gateway
    Agent -->|orders & FOR UPDATE refunds| Postgres
    Agent -->|public RPM/RPD & sessions| Redis
    Control --> Postgres
    Control --> Redis
```

For a chat request:

1. [gateway/app.py](gateway/app.py) receives the request and [gateway/auth.py](gateway/auth.py) authenticates the Bearer API key.
2. [gateway/limits.py](gateway/limits.py) enforces per-key RPM rate limits.
3. [gateway/guardrails/schema.py](gateway/guardrails/schema.py) validates any client JSON schema upfront.
4. If the request names a saved prompt, [gateway/prompts.py](gateway/prompts.py) fills in its variables, so the checks below also see the finished text. [gateway/guardrails/pii.py](gateway/guardrails/pii.py) redacts PII from the request; everything after this uses only the redacted copy.
5. [gateway/guardrails/topics.py](gateway/guardrails/topics.py) checks blocked topics (English/Hindi keywords, then free-tier classifier with a 1-hour Redis cache).
6. [gateway/budget.py](gateway/budget.py) runs a read-only budget pre-check (rejecting teams already at their limit even if the answer is cached), then [gateway/cache.py](gateway/cache.py) runs exact-match Redis lookup followed by the three-step semantic check via [gateway/embeddings.py](gateway/embeddings.py) and [gateway/classifier.py](gateway/classifier.py). Hits return immediately (JSON or SSE) at zero team cost.
7. On a miss or bypass, [gateway/router.py](gateway/router.py) orders candidate models and [gateway/budget.py](gateway/budget.py) reserves team budget before calling upstream.
8. [gateway/execution.py](gateway/execution.py) calls adapters in [gateway/providers/](gateway/providers/) with retries, [gateway/breaker.py](gateway/breaker.py) circuit breakers, chaos handling, and fallback within one 90-second deadline.
9. If a JSON schema was requested, [gateway/guardrails/schema.py](gateway/guardrails/schema.py) validates the answer and makes at most one budgeted repair call before returning JSON or replaying SSE.
10. [gateway/budget.py](gateway/budget.py) settles exact spend in `finally`, [gateway/cache.py](gateway/cache.py) stores eligible complete answers in background tasks, and [gateway/traces.py](gateway/traces.py) enqueues one redacted trace via `put_nowait` for [worker/traces.py](worker/traces.py) to batch-insert into Postgres.

## Where things are

| Path | What it does |
|---|---|
| [gateway/](gateway/) | Public service: auth, rate limits, budgets, semantic cache, embeddings, trace queue, routing, circuit breakers, chat pipeline, `/api/*`, `/admin*` & `/agent*` proxy |
| [gateway/guardrails/](gateway/guardrails/) | PII redaction, blocked-topic classification, and JSON schema validation/repair |
| [gateway/providers/](gateway/providers/) | One adapter per provider API style, plus an in-memory mock for tests |
| [control/](control/) | Internal control plane: `/admin` login, dashboard, traces, teams, prompts, datasets and evals pages, and evaluation hooks |
| [worker/](worker/) | Background Redis Stream consumers: one saves traces to Postgres, one runs evals; both recover unfinished work with `XAUTOCLAIM` |
| [agent/](agent/) | Reference customer refund assistant (`/agent`): custom 6-step loop, `FOR UPDATE` refund tools, Redis public limits, expiring sessions, and UI |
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

## Saved prompts and evals

A request can name a saved prompt instead of sending its text:

```json
{"model": "auto", "prompt": {"name": "refund-classifier", "variables": {"message": "My order never arrived"}}}
```

Add `"version": 1` to use a fixed version; without it, the live version is used. Any `messages` are added after the prompt. A missing variable returns 400 `missing_prompt_variable`.

The migrations add a `refund-classifier` prompt with two versions and a 20-question `refund-messages` dataset, so an eval can be started straight away from `/admin/evals`. An answer is correct only if it is exactly the expected word, ignoring case and surrounding punctuation. If a model runs out of free quota, the run ends as `partial` and can be resumed; answers already saved are not asked again.

## Run it locally

You only need Docker.

```bash
cp .env.example .env    # add provider key(s); set SESSION_SECRET + ADMIN_PASSWORD for /admin
docker compose up -d --build
```

This starts Postgres, Redis, the migrations job, the gateway, the control service, the trace worker, and the refund agent. The gateway (`/admin` dashboard and `/agent` refund assistant) is at `http://localhost:8000`.

To enable `/agent`, provision its dedicated team and hashed API key (printed once on request) and seed the four demo orders (`TOM-1001`..`TOM-1004`). For new visitors, the agent also resets these orders about 12 hours after the last reset, so the eligible ones never become too old to try:

```bash
uv run python scripts/create_agent_key.py --print-key   # copy AGENT_API_KEY into .env
uv run python scripts/seed_demo_orders.py --reset
docker compose up -d agent
```

To run the code outside Docker while developing, you also need Python 3.15 and [uv](https://docs.astral.sh/uv/). Stop the app containers first, because they use the same ports:

```bash
docker compose stop gateway control worker agent
uv sync
uv run python -m migrations.runner
```

Then start each service in its own terminal:

```bash
uv run uvicorn control.app:app --port 8001
uv run uvicorn agent.app:app --port 8002
uv run uvicorn gateway.app:app --port 8000
uv run python -m worker.main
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
4. Create the **worker** service from the same `Dockerfile`, without a public domain. Set its start command to `uv run --no-sync python -m worker.main`.
5. Create the **agent** service from the same `Dockerfile`, without a public domain. Set its start command to `sh -c "uv run --no-sync uvicorn agent.app:app --host 0.0.0.0 --port 8002"`.
6. Set the variables listed in `.env.example` on the services (`SESSION_SECRET`, `ADMIN_PASSWORD`, and `JUDGE_PASSWORD` on `control`; `AGENT_API_KEY` and `GATEWAY_URL=http://gateway.railway.internal:8000` on `agent`). The worker needs the same `GATEWAY_URL` for evals. On the gateway, set `CONTROL_URL=http://control.railway.internal:8001` and `AGENT_URL=http://agent.railway.internal:8002`.
7. Run the migrations (and `scripts/create_agent_key.py --print-key` + `scripts/seed_demo_orders.py --reset`) against the production database.
8. Open `/healthz` on the public domain. Both `postgres` and `redis` should be `ok`.
