-- Release a half-open probe lock only if this caller still owns the token.
-- Used by gateway/breaker.py when a probe is cancelled or skipped before calling upstream.
-- KEYS[1]: probe lock key
-- ARGV[1]: probe_token
-- Returns: 1 if released, 0 otherwise

if redis.call("GET", KEYS[1]) == ARGV[1] then
    redis.call("DEL", KEYS[1])
    return 1
end
return 0
