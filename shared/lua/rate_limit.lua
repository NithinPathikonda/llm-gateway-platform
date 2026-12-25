-- Atomic 60-second sliding-window rate limiter per API key.
-- Used by gateway/limits.py right after authentication. Runs in Lua using Redis TIME so
-- pruning old entries, checking the RPM limit, and recording the request are atomic.
-- KEYS[1]: rl:{key_id}
-- ARGV[1]: optional now_ms override (empty string -> Redis server TIME)
-- ARGV[2]: rpm limit (integer >= 1)
-- ARGV[3]: unique member id
-- ARGV[4]: window_ms (60000)
-- Returns: {allowed (0|1), current_count, retry_after_s}

local now_ms
if ARGV[1] ~= "" then
    now_ms = tonumber(ARGV[1])
else
    local t = redis.call("TIME")
    now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end

local limit = tonumber(ARGV[2])
local member = ARGV[3]
local window_ms = tonumber(ARGV[4]) or 60000

redis.call("ZREMRANGEBYSCORE", KEYS[1], "-inf", now_ms - window_ms)
local count = redis.call("ZCARD", KEYS[1])

if count >= limit then
    local oldest = redis.call("ZRANGE", KEYS[1], 0, 0, "WITHSCORES")
    local oldest_ms = now_ms
    if oldest and oldest[2] then
        oldest_ms = tonumber(oldest[2]) or now_ms
    end
    local remaining_ms = (oldest_ms + window_ms) - now_ms
    local retry_after = math.ceil(remaining_ms / 1000)
    if retry_after < 1 then
        retry_after = 1
    end
    return {0, count, retry_after}
end

redis.call("ZADD", KEYS[1], now_ms, member)
redis.call("EXPIRE", KEYS[1], math.ceil(window_ms / 1000) + 10)
return {1, count + 1, 0}
