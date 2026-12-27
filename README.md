# Tomato AI Platform

One API for using many AI models safely. Apps send OpenAI-style requests to this gateway. It chooses a model, protects customer data, controls spending, and records what happened.

**Built by [Nithin Pathikonda](https://github.com/NithinPathikonda) for India AI Open, Round 2.**

> **Live:** <https://gateway-production-35172179.up.railway.app>
>
> [Refund agent](https://gateway-production-35172179.up.railway.app/agent) · [Dashboard](https://gateway-production-35172179.up.railway.app/admin) ([test login](#logins)) · [Health](https://gateway-production-35172179.up.railway.app/healthz)
>
> **Status:** all main features are built, checked in local Docker with real models, and deployed. [CHECKLIST.md](CHECKLIST.md) shows what has also been checked on the live site.

## What it does

| Feature | In simple words |
|---|---|
| **One API** | Works with the OpenAI SDK: plain answers, streaming and tool calls |
| **Routing** | Picks the `cheapest`, `fastest` or `best` model for each team |
| **Fallback** | If a provider fails, another one answers |
| **Budgets and limits** | Limits requests per minute, tokens and rupees, even with many requests at once |
| **Privacy** | Hides emails, phone numbers, UPI IDs, cards, PAN and Aadhaar before a model sees them |
| **Topic blocking** | Refuses topics a team does not allow, in English and Hindi |
| **JSON answers** | Checks answers against a JSON schema, with one repair attempt |
| **Semantic cache** | Reuses an answer for the same question asked in different words |
| **Dashboard and traces** | Shows speed, errors, cost and every request |
| **Prompts and evals** | Saves prompt versions, tests them on several models, and switches without a deploy |
| **MCP server** | AI clients can ask "which team spent the most yesterday?" |
| **Refund agent** | An example app that looks up orders and issues refunds under strict rules |

[ARCHITECTURE.md](ARCHITECTURE.md) explains how each part works and why.

## Run it locally

You need Docker and a free [Gemini](https://aistudio.google.com/apikey) or [Groq](https://console.groq.com/keys) key. Use both to see fallback work.

```bash
cp .env.example .env    # add your keys, ADMIN_PASSWORD and SESSION_SECRET
EVAL_HOOKS_ENABLED=true docker compose up -d --build
curl http://localhost:8000/healthz
```

`SESSION_SECRET` can be any long random text, such as the output of `openssl rand -hex 32`.

| Address | What is there |
|---|---|
| `http://localhost:8000/v1` | The API |
| `http://localhost:8000/admin` | Dashboard, traces, teams, prompts and evals |
| `http://localhost:8000/agent` | Refund agent |
| `http://localhost:8000/mcp` | MCP server for AI clients |

The refund agent needs its own API key. Create one, put it in `.env` as `AGENT_API_KEY`, and restart the agent:

```bash
docker compose exec agent uv run --no-sync python scripts/create_agent_key.py --print-key
docker compose up -d agent
```

## Try it

Create a test team. Every field is optional:

```bash
curl -X POST http://localhost:8000/api/eval/team \
  -H "Content-Type: application/json" \
  -d '{"rpm": 20, "budget_inr": 10, "blocked_topics": ["gambling"]}'
```

Then use the key it returns:

```bash
export KEY=paste-the-key-here

curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Say hello"}]}'
```

Any OpenAI client works too:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="paste-the-key-here")
```

`model` can be a model ID from `GET /v1/models`. `auto` or an unknown name uses the team's routing policy.

**Make a provider fail on purpose.** The request should still work, and `X-Tomato-Provider` shows who answered:

```bash
curl -i http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -H "X-Tomato-Chaos: fail-provider=groq" \
  -d '{"model": "auto", "messages": [{"role": "user", "content": "Say hello"}]}'
```

**Use a saved prompt.** Without a `version`, the live one is used:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"model": "auto", "prompt": {"name": "refund-classifier", "variables": {"message": "My order never arrived"}}}'
```

**Run an eval.** Open `/admin/evals` and compare versions 1 and 2 of `refund-classifier` on the `refund-messages` dataset. Both are included. Results of our real runs, with 20 questions each:

| Model | Version 1 | Version 2 |
|---|---:|---:|
| Gemini 3.5 Flash Lite, local run | 40% | 100% |
| Gemini 3.5 Flash Lite, live run | 40% | 80% |
| Groq `gpt-oss-120b`, local run | 30% | 85% |

The same prompt and model scored 100% once and 80% once, because models can answer differently each time. All four live mistakes were orders above ₹1,000 that should go to a person. This is why the refund agent checks that rule in code and does not trust the model with it.

**Ask from an AI client.** Any MCP client that supports Streamable HTTP and custom headers can connect:

```json
{
  "mcpServers": {
    "tomato": {
      "url": "http://localhost:8000/mcp",
      "headers": {"Authorization": "Bearer YOUR_TOKEN"}
    }
  }
}
```

Then ask: *"Which team spent the most yesterday?"* With `MCP_ADMIN_TOKEN`, it sees every team. With a team's API key, it sees only that team. It can only read, and days follow India time.

### Useful headers

| Header | Direction | Meaning |
|---|---|---|
| `X-Tomato-Chaos: fail-provider=<name>` | Request | Fail this provider for this request only |
| `X-Tomato-Cache: bypass` | Request | Do not use the cache |
| `X-Tomato-Trace-Group: <id>` | Request | Group related requests in the traces page |
| `X-Tomato-Trace-Id` | Response | Find this request in the traces page |
| `X-Tomato-Provider`, `X-Tomato-Model` | Response | Who really answered |
| `X-Tomato-Fallback`, `X-Tomato-Cache` | Response | Whether fallback or the cache was used |
| `X-Tomato-Overhead-Ms` | Response | Time added by the gateway |

### Errors

Every error has the same shape: `{"error": {"message", "type", "param", "code"}}`.

| Status | Codes |
|---|---|
| 400 | `invalid_request`, `blocked_topic`, `missing_prompt_variable` |
| 401 | `invalid_api_key` |
| 413 | `invalid_request` (the request is larger than 4 MB) |
| 422 | `schema_validation_failed` |
| 429 | `rate_limit_exceeded`, `budget_exceeded`, `token_budget_exceeded` |
| 503 | `all_providers_failed`, `service_unavailable` |

## Logins

**Test login for the [live dashboard](https://gateway-production-35172179.up.railway.app/admin):** choose `judge` and enter the password `tomato-judge-2026`. It is public on purpose and has limited rights.

`/admin` has two logins, set with `ADMIN_PASSWORD` and `JUDGE_PASSWORD`. A blank password turns that login off.

- **admin** can change everything.
- **judge** can see everything, run evals and promote prompts. It can edit only the teams it created, up to ₹50 and 60 requests a minute.

No other password is stored in this repo.

## Code map

| Path | What is inside |
|---|---|
| [gateway/](gateway/) | The public API. Start with [app.py](gateway/app.py), then [pipeline.py](gateway/pipeline.py) |
| [gateway/guardrails/](gateway/guardrails/) | Privacy, topics and JSON checks |
| [gateway/providers/](gateway/providers/) | One adapter for each provider style |
| [control/](control/) | Admin pages, MCP server and test hooks |
| [worker/](worker/) | Saves traces and runs evals |
| [agent/](agent/) | Refund agent |
| [shared/](shared/) | Settings, database, Redis scripts and the model list |
| [migrations/](migrations/) | Database tables, as plain SQL |
| [tests/unit/](tests/unit/) | Automated tests |

## Tests

```bash
uv sync
uv run pytest -q
```

The 203 tests use fakes, so they need no network, database or keys. Running code outside Docker needs Python 3.15 and [uv](https://docs.astral.sh/uv/).

These call real providers and use free quota:

```bash
uv run python scripts/check_providers.py
uv run python scripts/check_sdk.py
```

## Load test

Measured on 25 December 2026. The goal is an added delay under 50 ms for 95% of requests (p95). This counts only our own work, not the wait for a model or for the cache's similar-question check.

| Test | Complete | p50 | p95 | Max |
|---|---:|---:|---:|---:|
| Live site: 50 users for 35 seconds, answers from the cache | 840 of 840 | 9 ms | **18 ms** | 52 ms |
| Local Docker: 50 streams of about 3 seconds always open, fake model | 492 of 492 | 2 ms | **4 ms** | 10 ms |
| Live site: 50 requests in the same instant, 3 rounds, answers from the cache | 150 of 150 | 12 to 58 ms | 25, 164 and 82 ms | 167 ms |

- The cache and the fake model are used because free model limits are far too small for a load test.
- The last test can miss the goal. The gateway runs on one process, so requests that arrive together wait for each other for a moment. None failed. Running more gateway copies would reduce this.
- Seven normal uncached requests on the live site, sent one at a time, had 21 to 47 ms of added delay.
- The first uncached request after a quiet period or restart took 110 to 170 ms. Unused database connections close after 60 seconds so that Neon can sleep, and opening a new one probably explains this.

Repeat the first test:

```bash
GATEWAY_URL=http://localhost:8000 uv run python scripts/load_test.py
```

## Deploy on Railway

Postgres runs on Neon; everything else runs on Railway. Create a Redis database and four services from this repo's `Dockerfile`:

| Service | Start command | Public |
|---|---|:-:|
| `gateway` | Default from the `Dockerfile` | Yes |
| `control` | `sh -c "uv run --no-sync uvicorn control.app:app --host 0.0.0.0 --port 8001"` | No |
| `worker` | `uv run --no-sync python -m worker.main` | No |
| `agent` | `sh -c "uv run --no-sync uvicorn agent.app:app --host 0.0.0.0 --port 8002"` | No |

1. Set `DATABASE_URL` and `REDIS_URL` on all four. Use Neon's direct (not pooled) address, without `channel_binding=require`.
2. On `gateway`, set the provider keys, `PORT=8000`, `CONTROL_URL=http://control.railway.internal:8001` and `AGENT_URL=http://agent.railway.internal:8002`.
3. On `control`, set `ADMIN_PASSWORD`, `JUDGE_PASSWORD`, `SESSION_SECRET`, `MCP_ADMIN_TOKEN` and `EVAL_HOOKS_ENABLED=true`. Set the pre-deploy command to `uv run --no-sync python -m migrations.runner`, which creates the tables.
4. On `worker` and `agent`, set `GATEWAY_URL=http://gateway.railway.internal:8000`. On `agent`, also set `AGENT_API_KEY`.
5. Open `/healthz` on the public address. Both `postgres` and `redis` should be `ok`.

[.env.example](.env.example) explains every setting.

## Feature status

| Area | Status |
|---|---|
| Gateway API, routing, fallback and circuit breaker | Working |
| Budgets and rate limits | Working |
| Privacy, blocked topics and JSON checks | Working, with the gaps below |
| Semantic cache | Working |
| Traces and dashboard | Working |
| Prompts, evals and admin pages | Working |
| Refund agent | Working |
| MCP server (bonus) | Working |
| Load test | Done, with [one case above the goal](#load-test) |
| Hindi name and address detection, A/B routing, shadow traffic | Not built |

[CHECKLIST.md](CHECKLIST.md) has the details, including what was checked on the live site.

## Known gaps

- Names, addresses and numbers written as words are not hidden.
- The cache was tuned on only 40 question pairs, and the sample eval has only 20 questions.
- Free models have small daily limits. When all of them run out, requests return 503.
- One backup, Qwen on Groq, is a preview model that Groq may remove. Requests would then skip it.
- The refund agent's daily limit is shared by all visitors.
- When many requests arrive in the same instant, the added delay can go above 50 ms (see [Load test](#load-test)).

## AI usage log

This is my project. I decided what to build and how it should behave, tested it, and released it. I used AI coding tools along the way, and I want to be clear about what they did.

| Who | What |
|---|---|
| **Me** | Owned the project from start to finish: set the direction, made the final decisions, handled testing, and managed the accounts, keys, deployment and releases |
| **Gemini** | Wrote most of the implementation and its first tests: the gateway, limits, guardrails, cache, traces, refund agent and MCP server. Also did a security review |
| **Claude** | Planned the design, reviewed each part, fixed bugs, and wrote the prompts, evals and team pages, the load test and most of these documents |

Each part was tested before it was merged, including against real models.
