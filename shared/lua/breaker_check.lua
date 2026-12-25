-- Atomic circuit-breaker check + half-open single-probe acquisition.
-- Used by gateway/breaker.py before each provider attempt. Runs in Lua so only one
-- concurrent caller can claim the half-open recovery probe lock (SET NX EX).
-- KEYS[1]: state hash key   ({prefix}:{provider}:{model}:state)
-- KEYS[2]: probe lock key   ({prefix}:{provider}:{model}:probe)
-- ARGV[1]: optional now_ms override (empty string -> Redis server TIME)
-- ARGV[2]: unique probe_token
-- ARGV[3]: probe lock TTL in seconds (15)
-- Returns: {allowed (0|1), state ("closed"|"open"|"half_open"|"half_open_busy"), open_until_ms}

local now_ms
if ARGV[1] ~= "" then
    now_ms = tonumber(ARGV[1])
else
    local t = redis.call("TIME")
    now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end

local state = redis.call("HGET", KEYS[1], "state")
if not state or state ~= "open" then
    return {1, "closed", 0}
end

local open_until_ms = tonumber(redis.call("HGET", KEYS[1], "open_until_ms")) or 0
if now_ms < open_until_ms then
    return {0, "open", open_until_ms}
end

-- Half-open: allow exactly ONE concurrent probe, guarded by SET NX EX 15.
local probe_ttl = tonumber(ARGV[3]) or 15
local acquired = redis.call("SET", KEYS[2], ARGV[2], "NX", "EX", probe_ttl)
if acquired then
    return {1, "half_open", open_until_ms}
end

return {0, "half_open_busy", open_until_ms}
