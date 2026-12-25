-- 001_initial_schema.sql
-- Initial Postgres + pgvector schema for Tomato AI Platform.
-- Money is stored as integer micro-rupees (INR 1 = 1,000,000), never floats.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS teams (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    default_route_id BIGINT NULL,
    budget_micro_inr BIGINT NOT NULL DEFAULT 20000000,
    token_budget BIGINT NULL,
    blocked_topics TEXT[] NOT NULL DEFAULT '{}',
    cache_enabled BOOLEAN NOT NULL DEFAULT TRUE,
    cache_threshold DOUBLE PRECISION NOT NULL DEFAULT 0.95,
    cache_ttl_s INTEGER NOT NULL DEFAULT 3600,
    is_eval BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS routes (
    id BIGSERIAL PRIMARY KEY,
    team_id BIGINT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    policy TEXT NOT NULL CHECK (policy IN ('cheapest', 'fastest', 'best')),
    allowed_models TEXT[] NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (team_id, name)
);

-- Resolve circular reference between teams.default_route_id and routes.team_id
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'fk_teams_default_route'
    ) THEN
        ALTER TABLE teams
            ADD CONSTRAINT fk_teams_default_route
            FOREIGN KEY (default_route_id) REFERENCES routes(id) ON DELETE SET NULL;
    END IF;
END $$;

CREATE TABLE IF NOT EXISTS api_keys (
    id BIGSERIAL PRIMARY KEY,
    team_id BIGINT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    key_hash TEXT NOT NULL UNIQUE,
    prefix TEXT NOT NULL,
    rpm INTEGER NOT NULL DEFAULT 60,
    revoked_at TIMESTAMPTZ NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_api_keys_team_id ON api_keys (team_id);

CREATE TABLE IF NOT EXISTS prompts (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    live_version INTEGER NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS prompt_versions (
    id BIGSERIAL PRIMARY KEY,
    prompt_id BIGINT NOT NULL REFERENCES prompts(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    template TEXT NOT NULL,
    variables TEXT[] NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (prompt_id, version)
);

CREATE TABLE IF NOT EXISTS datasets (
    id BIGSERIAL PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS dataset_items (
    id BIGSERIAL PRIMARY KEY,
    dataset_id BIGINT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    input JSONB NOT NULL,
    expected TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dataset_items_dataset_id ON dataset_items (dataset_id);

CREATE TABLE IF NOT EXISTS eval_runs (
    id BIGSERIAL PRIMARY KEY,
    prompt_id BIGINT NOT NULL REFERENCES prompts(id) ON DELETE CASCADE,
    dataset_id BIGINT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    versions INTEGER[] NOT NULL,
    models TEXT[] NOT NULL,
    status TEXT NOT NULL DEFAULT 'queued',
    error TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at TIMESTAMPTZ NULL,
    finished_at TIMESTAMPTZ NULL
);

CREATE TABLE IF NOT EXISTS eval_results (
    id BIGSERIAL PRIMARY KEY,
    run_id BIGINT NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
    item_id BIGINT NOT NULL REFERENCES dataset_items(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    model TEXT NOT NULL,
    output TEXT NOT NULL,
    correct BOOLEAN NOT NULL,
    latency_ms INTEGER NOT NULL,
    tokens INTEGER NOT NULL,
    cost_micro_inr BIGINT NOT NULL,
    UNIQUE (run_id, item_id, version, model)
);

CREATE TABLE IF NOT EXISTS cache_entries (
    id BIGSERIAL PRIMARY KEY,
    team_id BIGINT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    scope_hash TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    embedding vector(768) NOT NULL,
    response JSONB NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cache_entries_team_scope ON cache_entries (team_id, scope_hash);

CREATE TABLE IF NOT EXISTS traces (
    id TEXT PRIMARY KEY,
    team_id BIGINT NULL REFERENCES teams(id) ON DELETE SET NULL,
    key_id BIGINT NULL REFERENCES api_keys(id) ON DELETE SET NULL,
    trace_group TEXT NULL,
    ts TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    route TEXT NULL,
    policy TEXT NULL,
    requested_model TEXT NULL,
    provider TEXT NULL,
    model TEXT NULL,
    prompt_name TEXT NULL,
    prompt_version INTEGER NULL,
    status INTEGER NOT NULL,
    error_code TEXT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    usage_estimated BOOLEAN NOT NULL DEFAULT FALSE,
    cost_micro_inr BIGINT NOT NULL DEFAULT 0,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    ttft_ms INTEGER NULL,
    overhead_ms INTEGER NOT NULL DEFAULT 0,
    cache_status TEXT NOT NULL DEFAULT 'MISS',
    fallback BOOLEAN NOT NULL DEFAULT FALSE,
    attempts JSONB NOT NULL DEFAULT '[]'::jsonb,
    redacted_request JSONB NULL,
    redacted_response TEXT NULL
);

CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces (ts);
CREATE INDEX IF NOT EXISTS idx_traces_team_ts ON traces (team_id, ts);
CREATE INDEX IF NOT EXISTS idx_traces_trace_group ON traces (trace_group);

CREATE TABLE IF NOT EXISTS orders (
    id BIGSERIAL PRIMARY KEY,
    order_code TEXT NOT NULL UNIQUE,
    customer_name TEXT NOT NULL,
    amount_micro_inr BIGINT NOT NULL,
    status TEXT NOT NULL DEFAULT 'delivered',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS refunds (
    id BIGSERIAL PRIMARY KEY,
    order_id BIGINT NOT NULL UNIQUE REFERENCES orders(id) ON DELETE CASCADE,
    amount_micro_inr BIGINT NOT NULL,
    reason TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'approved',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
