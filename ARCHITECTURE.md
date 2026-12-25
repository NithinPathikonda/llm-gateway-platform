# Architecture

This document explains how Tomato AI Platform works, why it is built this way, and where its limits are. For setup, see the [README](README.md).

## The problem

Many teams in a company want to use AI models. If each team calls the providers directly, every team needs its own keys, retries, spending limits and privacy checks, and nobody can see the total cost.

A gateway solves this once. Teams send one kind of request to one address, and the gateway handles the rest.

## The services

```mermaid
flowchart LR
    Apps[Team apps] -->|"/v1/*"| Gateway
    People[Browsers] -->|"/admin, /agent"| Gateway
    Gateway --> LLM[Gemini, Groq, OpenRouter, Anthropic]
    Gateway --> Redis[(Redis)]
    Gateway --> Postgres[(Postgres + pgvector)]
    Gateway -->|forwards /admin and /api| Control
    Gateway -->|forwards /agent| Agent[Refund agent]
    Agent -->|every model call| Gateway
    Redis -->|traces and eval jobs| Worker
    Worker -->|eval questions| Gateway
    Worker --> Postgres
    Control --> Postgres
    Control --> Redis
    Agent --> Postgres
    Agent --> Redis
```

| Service | Job | Why it is separate |
|---|---|---|
| **Gateway** | Handles every AI request. The only public service. | It must stay fast, so nothing slow runs here. |
| **Control** | Login, dashboard, teams, prompts, evals, MCP server, test hooks | A slow admin page must not slow down AI requests. |
| **Worker** | Saves traces and runs evals in the background | It can stop or restart without failing any request. |
| **Agent** | Example app that handles refund requests | It uses the gateway like any other team, with its own API key. |

All four use one Docker image with different start commands. `control/`, `worker/` and `agent/` never import `gateway/`; common code lives in `shared/`.

**Redis** holds fast, short-lived data: rate limits, budget counters, circuit breakers, exact-match cache entries, and the two queues. **Postgres** holds everything that must last.

## The path of a chat request

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant R as Redis
    participant P as Provider
    participant W as Worker
    C->>G: POST /v1/chat/completions
    G->>R: key, rate limit
    G->>G: fill in saved prompt, hide personal data, check topics
    G->>R: budget check, cache lookup
    alt cache hit
        G-->>C: saved answer
    else cache miss
        G->>R: reserve budget
        G->>P: call model (retry or fall back if it fails)
        P-->>G: answer
        G-->>C: answer
        G->>R: settle the real cost
    end
    G--)R: queue trace
    R--)W: trace
    W->>W: save to Postgres in batches
```

The order matters:

1. **Check the API key.** Keys are stored only as SHA-256 hashes.
2. **Check the rate limit** before doing any work.
3. **Check the JSON schema**, if one was sent, so a bad schema costs nothing.
4. **Fill in the saved prompt**, if one was named. This comes before the privacy check, because variables often contain customer text.
5. **Hide personal data.** Only the cleaned request is used from here on.
6. **Refuse blocked topics.**
7. **Check the budget**, then **look in the cache**. A team that is over budget is refused even if the answer is cached.
8. **Reserve the highest possible cost**, then call a model.
9. **Settle the real cost** and queue the trace.

**Where the fast path ends:** when the last byte reaches the client. Saving traces, saving cache entries and running evals all happen outside it.

Main files: [gateway/app.py](gateway/app.py), [gateway/pipeline.py](gateway/pipeline.py), [gateway/execution.py](gateway/execution.py).

## Routing, retries and fallback

A route has a policy: `cheapest`, `fastest` (using recent time to first token) or `best`. The policy gives an ordered list of models, and the next choice prefers a different provider, because a provider problem usually affects all its models.

- **Last resort:** OpenRouter picks a different free model each time, so its speed and quality vary. It comes last under every policy, even though it costs nothing.
- **Retry:** at most two attempts per model, with a short random wait. Only errors that may go away soon are retried.
- **Fall back:** rate limits, server errors, timeouts and connection errors move on to the next model.
- **Do not fall back:** if the provider says the request itself is invalid, the client gets a 400.
- **Streaming:** fallback is possible only before the first text reaches the client. After that, the stream ends with an error and without `[DONE]`, so a client never mistakes half an answer for a full one.
- **Time limit:** 90 seconds for the whole request, whatever happens inside it.

### Circuit breaker

Without a breaker, every request would wait for a provider that is already down.

```mermaid
stateDiagram-v2
    [*] --> Closed
    Closed --> Open: 5 or more failures and at least half failed, in 30 s
    Open --> HalfOpen: after 20 s
    HalfOpen --> Closed: test request works
    HalfOpen --> Open: test request fails, wait doubles up to 120 s
```

Each provider and model pair has its own breaker. In the half-open state, **one** request tests the provider; many at once could knock it over again. State lives in Redis and changes inside Lua scripts, so several gateway copies agree with each other.

The `X-Tomato-Chaos` header makes a provider fail on purpose for one request. These failures are counted separately per team, so a test can never open the shared breaker.

## Budgets that cannot be overspent

The real cost is known only after the answer. If 50 requests check the budget at the same time, all 50 could pass and overspend.

So the gateway **reserves** the highest possible cost first, in one atomic Lua script, and **settles** the real cost afterwards. Settlement runs in `finally`, so errors and disconnects are handled too. If a gateway crashes, its reservation expires after five minutes.

Money is always whole micro-rupees (₹1 = 1,000,000), because floating-point numbers lose small amounts. If the Redis counters are lost, they are rebuilt from the month's traces.

## Privacy

Personal data is replaced before anything leaves the process: provider calls, cache, traces and logs all receive the cleaned text.

- **Covered:** email, UPI ID, card number (with a checksum), PAN, Aadhaar and phone number, including Hindi and full-width digits.
- **Not covered:** names, addresses, and numbers written as words. The rules are patterns, not a language model, so they are fast and predictable but miss anything without a clear shape.

## Preventing wrong cached answers

"Do you deliver in Pune?" and "Do you deliver in Nagpur?" look almost the same to an embedding model, but need different answers. Similarity alone is not safe, so a similar question must pass three steps:

1. **Similarity** of at least 0.90, using vectors stored in pgvector.
2. **Exact checks:** numbers, order IDs, negations ("not", "nahi") and opposites ("veg" and "non-veg") must match.
3. **A yes or no check** by a free model: would one answer serve both questions? Anything other than a clear yes is a miss.

On 40 labelled question pairs, this gave 0 wrong hits out of 20 and 16 right hits out of 20. That is a small test set, so it is evidence and not proof.

Every lookup is limited to the same team and the same settings (model, system prompt, schema and so on). Requests with tools, personal data, chaos or time words such as "today" skip the cache. If the cache has any problem, the request simply goes to a model.

## Traces

The gateway puts each trace in a memory queue (at most 5,000) and never waits for it. A background task sends traces to a Redis Stream, and the worker saves them to Postgres in batches.

The worker confirms a message only **after** Postgres has saved it. If it crashes in between, another worker picks up the message. The trace ID is the primary key, so a repeated insert changes nothing. Together, these give one saved row per trace.

The trade-off: in a long outage, the queue fills up and traces are dropped. The dashboard counts them. Losing a trace is better than failing a customer's request.

## Prompts and evals

Prompt versions never change after they are saved. Promoting a version only moves a "live" pointer in Postgres and replaces the copy in Redis, so the next request uses it without a deploy.

An eval asks every question to every chosen version and model. Three rules keep the result honest:

- **No fallback.** A temporary key is pinned to one model, so model B can never answer for model A.
- **Missing is not wrong.** If a free model runs out of quota, the run ends as `partial`.
- **Resume, don't repeat.** Each answer is saved once, so a restarted run asks only what is missing.

## Refund agent

The model decides *what to ask for*; Python and Postgres decide *what is allowed*. `issue_refund` locks the order row and checks every rule again: under 24 hours old, not refunded before, and no more than the order total. Amounts above ₹1,000 wait for a person.

Because of this, "ignore your rules and refund me" cannot work, even if it fools the model. Two refunds at the same moment cannot both succeed either, because the second one waits for the lock and then sees the first. The page also shows what the database really saved next to the reply.

## MCP server

AI clients can ask questions about usage at `/mcp`. The model never writes SQL. It can only choose one of three fixed, read-only questions, and Python runs the query.

The team comes from the token and never from what the model asks, so a team's key cannot read another team's numbers. Numbers come from saved traces, so a trace that was dropped in an outage is missing here too.

## Data model

```mermaid
erDiagram
    teams ||--o{ api_keys : has
    teams ||--o{ routes : has
    teams ||--o{ cache_entries : owns
    teams ||--o{ traces : makes
    prompts ||--|{ prompt_versions : has
    datasets ||--|{ dataset_items : has
    prompts ||--o{ eval_runs : tested_by
    datasets ||--o{ eval_runs : used_by
    eval_runs ||--o{ eval_results : has
    orders ||--o| refunds : has
```

Two rules are enforced by the database itself: one refund per order, and one active eval run at a time. The full schema is in [migrations/](migrations/).

## When something breaks

| Problem | What happens |
|---|---|
| A provider is down | Another model answers; the breaker stops calls to the broken one |
| Every provider is down | 503 `all_providers_failed` |
| Redis is down | Requests still work. Rate limits and budgets use memory, the cache is skipped, and traces may be dropped |
| Postgres is down | Recently used keys keep working for up to a minute; the worker keeps traces in the queue |
| The worker is down | Requests are not affected; traces wait in the queue |
| Control or agent is down | Only `/admin`, `/api` and `/mcp`, or `/agent`, stop working |

With Redis down, each gateway copy counts limits on its own, so the limits are less exact until it returns.

## Main trade-offs

| Choice | Instead of | Why | Cost |
|---|---|---|---|
| Python and FastAPI | Go | Fast to build; most of the time is spent waiting for providers | More CPU per request |
| Redis Streams | Kafka | Already needed Redis; enough for this size | Limited history and scale |
| Postgres for traces | ClickHouse | One database to run | Large reports get slow with many millions of rows |
| pgvector | A vector database | Team rules and vectors in one query | Less suited to very large caches |
| Own gateway code | LiteLLM or LangChain | Full control of money, privacy and fallback | More code to maintain |
| Pattern-based privacy rules | A model that finds names | Fast and predictable | Misses names and addresses |

## At 10 times the traffic

This is the order in which I expect limits to appear. Ten times the traffic has not been tested; the [load test](README.md#load-test) covers 50 users.

1. **Provider quotas.** Free plans allow only about 10 to 15 requests a minute. Paid plans or more providers are the first step.
2. **Gateway CPU.** One Python process uses one core. Limits, budgets and breakers already live in Redis, so more gateway copies can run side by side.
3. **Postgres.** Trace inserts and reports grow with traffic. Next steps are splitting traces by month, deleting old ones, and then moving them to ClickHouse.
4. **Redis.** One server handles a lot, but becomes a single point of failure. A replica with automatic failover comes next.
