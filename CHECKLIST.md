# Checklist

The single source of truth for progress.

- **Built:** the code exists and automated tests for it pass.
- **Live:** the behaviour was checked on the deployed URL.
- ✅ done · 🟡 partly done · ⬜ not done or not confirmed

Do not mark something done because the code looks right. Last reviewed: 25 Dec 2026, with 201 unit tests passing and local Docker Compose end-to-end verification completed across gateway, control, worker, agent, Postgres, and Redis. The public deployment is running on Railway and Neon.

Live address: <https://gateway-production-35172179.up.railway.app>

**Next:** the remaining live checks, then M10.

## Scoring map

| Area | Points | Milestone |
|---|---:|---|
| Gateway API | 15 | M1 |
| Routing and resilience | 15 | M2 |
| Budgets and limits | 10 | M3 |
| Guardrails | 12 | M4 |
| Semantic cache | 8 | M5 |
| Observability | 10 | M6 |
| Prompt registry and evals | 12 | M7 |
| Reference agent | 8 | M8 |
| Engineering | 10 | M0, M9, M10 |
| Bonus | up to 30 | M8 |

These are **build milestones**. Their numbers differ from the brief's requirement numbers, which are shown in brackets below.

## M0: Foundation

| Item | Built | Live |
|---|:-:|:-:|
| Typed settings, Postgres and Redis clients, SQL migrations | ✅ | ✅ |
| Dockerfile and Compose stack | ✅ | ✅ |
| `/healthz` reports Postgres and Redis | ✅ | ✅ |
| Public deployment | ✅ | ✅ |

Compose stack (`postgres`, `redis`, `migrate`, `control`, `gateway`, `worker`) is verified running end to end locally.

## M1: Gateway API (brief M1)

| Item | Built | Live |
|---|:-:|:-:|
| Per-team API keys, stored only as hashes | ✅ | ⬜ |
| Plain and streaming chat completions | ✅ | ✅ |
| Tool calls, plain and streaming | ✅ | 🟡 |
| Gemini, Groq and Anthropic adapters | ✅ | 🟡 |
| `POST /api/eval/team` and `GET /api/eval/providers` | ✅ | ✅ |
| Unknown model names accepted | ✅ | ✅ |
| Standard error format | ✅ | ✅ |
| OpenAI SDK check passes on every provider | 🟡 | 🟡 |

Unknown models currently use the cheapest configured model. Team policy arrives in M2.

## M2: Routing and resilience (brief M2)

| Item | Built | Live |
|---|:-:|:-:|
| `cheapest`, `fastest` and `best` policies per route | ✅ | 🟡 |
| `auto` and unknown models follow the team's policy | ✅ | ✅ |
| Fallback on 429, 5xx, timeout and connection errors | ✅ | 🟡 |
| Retries with backoff and jitter; other 4xx are not retried | ✅ | ⬜ |
| Breaker opens, allows one half-open probe, then closes | ✅ | ⬜ |
| Chaos on each provider still returns 200, plain and streaming | ✅ | ✅ |
| Chaos never opens the shared breaker | ✅ | ⬜ |
| `X-Tomato-Fallback` reports the truth | ✅ | ✅ |

## M3: Budgets and rate limits (brief M3)

| Item | Built | Live |
|---|:-:|:-:|
| Per-key requests per minute: with `rpm: 3`, the 4th call is 429 | ✅ | ✅ |
| Per-team token and ₹ budgets | ✅ | 🟡 |
| 429s say the limit, the usage and when to retry or when it resets | ✅ | ⬜ |
| 50 parallel calls cannot overspend | ✅ | ✅ |
| Recorded tokens equal the provider's counts | ✅ | ⬜ |
| Reservation settled after errors and disconnects | ✅ | ⬜ |
| Daily cap on real provider spend | ✅ | ⬜ |

## M4: Guardrails (brief M5)

| Item | Built | Live |
|---|:-:|:-:|
| Phone, email, Aadhaar and PAN redacted before the provider | ✅ | 🟡 |
| Redaction covers system text, tool arguments and tool results | ✅ | ⬜ |
| No PII in logs, traces or cache | ✅ | ⬜ |
| Blocked topics refused, including paraphrases | ✅ | ✅ |
| JSON schema validated, with exactly one repair retry | ✅ | 🟡 |
| Order IDs and prices are not mistaken for PII | ✅ | ⬜ |

Logs, semantic cache entries, and queued/persisted Postgres traces all enforce PII redaction (verified with 0 raw phone/email matches across Redis and Postgres).

## M5: Semantic cache (brief M4)

| Item | Built | Live |
|---|:-:|:-:|
| A paraphrase hits | ✅ | ✅ |
| Per-team similarity threshold and TTL | ✅ | ⬜ |
| One team never receives another team's answer | ✅ | ⬜ |
| Changed numbers, IDs, negation or opposites miss | ✅ | 🟡 |
| Threshold chosen from labelled pairs with zero wrong hits | ✅ | ⬜ |
| Tool, PII, chaos and time-sensitive requests skip the cache | ✅ | 🟡 |
| Embedding failure becomes a miss, not an error | ✅ | ⬜ |
| Hit-rate metric | ✅ | ✅ |

Verified locally in Docker Compose (`EVAL_HOOKS_ENABLED=true`, three-step verification at default candidate threshold `0.90` with `0/20` wrong hits and `16/20` right hits on 40 labelled pairs via `scripts/tune_cache_threshold.py`, plus `docker compose pause/unpause postgres` resilience); the Live column shows what was also checked on the public URL.

## M6: Observability (brief M7)

| Item | Built | Live |
|---|:-:|:-:|
| Trace with route, provider, tokens, ₹, latency, cache and fallback | ✅ | ⬜ |
| Gateway → queue → worker → trace store | ✅ | ✅ |
| Requests succeed with the worker stopped or Redis slow | ✅ | ⬜ |
| Worker recovers unfinished messages without duplicates | ✅ | ⬜ |
| Dashboard: p50 and p95 latency, error rate, spend by team | ✅ | ✅ |
| Dashboard totals match SQL | ✅ | ⬜ |

Verified locally in Docker Compose (plain, stream, chaos, cache hit, 429, blocked topic, worker stop/restart, Redis pause, 20 s Postgres pause, PII scan across Redis + Postgres, logged-out `/admin` check, and `/admin` vs direct SQL parity); the Live column shows what was also checked on the public URL.

## M7: Prompts, evals and admin UI (brief M6, G1)

| Item | Built | Live |
|---|:-:|:-:|
| Immutable prompt versions with variables | ✅ | ⬜ |
| Eval datasets | ✅ | ✅ |
| Background run: v1 and v2 on 2 models | ✅ | 🟡 |
| Report compares accuracy, latency and cost | ✅ | ✅ |
| Promotion changes the next request without a deploy | ✅ | ✅ |
| Fallback off during evals, so results belong to the right model | ✅ | ⬜ |
| Admin UI for teams, keys, budgets and policies | ✅ | ⬜ |

## M8: Refund agent and MCP server (brief M8, bonus)

| Item | Built | Live |
|---|:-:|:-:|
| Agent calls LLMs only through the gateway | ✅ | ✅ |
| Tools work on the mock orders database | ✅ | ✅ |
| Eligible, late, duplicate and high-value refunds handled correctly | ✅ | 🟡 |
| Refund rules enforced in code, not only in the prompt | ✅ | 🟡 |
| Agent traces grouped and visible | ✅ | ⬜ |
| Bonus: MCP server answers "which team spent the most yesterday?" | ✅ | ✅ |

Refund agent verified locally in Docker Compose (`/agent` through gateway proxy, `TOM-1001`..`TOM-1004`, repeat refund rejection, prompt-injection rejection, post-tool Gemini completions, and grouped traces in `/admin/traces`); The MCP server was checked the same way with the official client. It was then checked on the public URL with the admin token and a team key, and its totals matched the dashboard.

## M9: Load test and documentation (brief G2)

| Item | Built | Live |
|---|:-:|:-:|
| 50 concurrent streams, gateway overhead p95 under 50 ms | ✅ | 🟡 |
| Method and measured numbers in the README | ✅ | ✅ |
| README: setup, test login, feature status, known gaps, AI usage | ✅ | ✅ |
| [Architecture document](docs/ARCHITECTURE.md) with diagram, data model and trade-offs | ✅ | ✅ |

On the live site, 50 steady users gave a p95 of 18 ms. When all 50 requests arrived in the same instant, p95 ranged from 25 to 164 ms, so Live is marked partly done.

## M10: Before submitting

- [ ] All tests pass from a fresh clone
- [ ] `verify-contract` passes on the live URL for every provider
- [ ] `EVAL_HOOKS_ENABLED=true` on the submitted deployment
- [x] It still works after redeploying every app service and after 11 idle minutes
- [ ] Full git history scanned for secrets
- [ ] Repo is public and opens in a private window
- [ ] Provider credit and spending cap checked
- [ ] The owner can explain where the hot path ends, how the breaker opens and closes, how wrong cache answers are prevented, and what breaks first at 10x traffic

## Only if everything above is done

- [ ] Shadow traffic with a comparison report (G3)
- [ ] A/B routing with online metrics
- [ ] PII detection for Hindi text
