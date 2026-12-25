-- 002_semantic_cache.sql
-- Semantic cache deduplication key, composite indexes, and default candidate threshold (0.90).

ALTER TABLE teams
    ALTER COLUMN cache_threshold SET DEFAULT 0.90;

UPDATE teams
SET cache_threshold = 0.90
WHERE cache_threshold = 0.95;

ALTER TABLE cache_entries
    ADD COLUMN IF NOT EXISTS prompt_hash TEXT NULL;

-- Prevent duplicate semantic rows for the same team, scope, and normalized question.
CREATE UNIQUE INDEX IF NOT EXISTS idx_cache_entries_dedup
    ON cache_entries (team_id, scope_hash, prompt_hash)
    WHERE prompt_hash IS NOT NULL;

-- Speed up filtered semantic lookups (equality columns first, range column last).
CREATE INDEX IF NOT EXISTS idx_cache_entries_team_scope_expires
    ON cache_entries (team_id, scope_hash, expires_at);

-- Speed up opportunistic batch cleanup of a team's expired rows on write.
CREATE INDEX IF NOT EXISTS idx_cache_entries_team_expires
    ON cache_entries (team_id, expires_at);
