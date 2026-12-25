# Tomato AI Platform

Milestone 0 foundation: repository structure, Docker/Compose setup, plain SQL migrations, `/healthz` endpoint, and provider connectivity smoke check.

## Local Setup

1. Copy `.env.example` to `.env` and fill in your values (never commit `.env`):
   ```bash
   cp .env.example .env
   ```
2. Install dependencies with `uv` (Python 3.15):
   ```bash
   uv sync
   ```
3. Start local Postgres (with `pgvector`) and Redis (with AOF):
   ```bash
   docker compose up -d postgres redis
   ```
4. Run SQL migrations:
   ```bash
   uv run python -m migrations.runner
   ```
5. Start the gateway:
   ```bash
   uv run uvicorn gateway.app:app --host 0.0.0.0 --port 8000
   ```
6. Verify health:
   ```bash
   curl -i http://localhost:8000/healthz
   ```
7. Smoke-test configured LLM providers (Gemini, Groq, Anthropic):
   ```bash
   uv run python scripts/check_providers.py
   ```

## Railway Deployment (Milestone 0)

- Create a Railway project with:
  1. A **Redis** service (small volume, AOF enabled).
  2. A **gateway** service built from this `Dockerfile`.
- Set `DATABASE_URL` (Neon direct connection string with `sslmode=require`) and `REDIS_URL` (Railway internal Redis URL) in Railway service variables.
- Run migrations once against Neon:
  ```bash
  uv run python -m migrations.runner
  ```
- Check `https://<your-railway-domain>/healthz` — both `postgres` and `redis` should report `"ok"`.
