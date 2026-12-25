-- Atomic circuit-breaker outcome recording (30 s sliding window, open/close/re-open).
-- Used by gateway/breaker.py after provider outcomes. Runs in Lua so failure-rate
-- calculation and state transitions cannot race across concurrent gateway requests.
-- KEYS[1]: state hash key   ({prefix}:{provider}:{model}:state)
-- KEYS[2]: events zset key  ({prefix}:{provider}:{model}:events)
-- KEYS[3]: probe lock key   ({prefix}:{provider}:{model}:probe)
-- ARGV[1]: optional now_ms override (empty string -> Redis server TIME)
-- ARGV[2]: is_success ("1" or "0")
-- ARGV[3]: was_probe ("1" or "0")
-- ARGV[4]: probe_token
-- ARGV[5]: retry_after_ms ("0" if none)
-- ARGV[6]: unique event_id
-- Returns: {new_state, open_until_ms}

local WINDOW_MS = 30000
local BASE_OPEN_MS = 20000
local MAX_OPEN_MS = 120000
local MIN_FAILURES = 5

local now_ms
if ARGV[1] ~= "" then
    now_ms = tonumber(ARGV[1])
else
    local t = redis.call("TIME")
    now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end

local is_success = tonumber(ARGV[2]) == 1
local was_probe = tonumber(ARGV[3]) == 1
local probe_token = ARGV[4]
local retry_after_ms = tonumber(ARGV[5]) or 0
local event_id = ARGV[6]

if was_probe then
    -- The lock expires after 15 s, but a slow provider can take longer to answer. Ignore
    -- a late probe only if another request took over or the breaker has re-opened since.
    local owner = redis.call("GET", KEYS[3])
    local open_until = tonumber(redis.call("HGET", KEYS[1], "open_until_ms")) or 0
    local taken_over = owner and owner ~= probe_token
    local reopened = not owner and now_ms < open_until
    if probe_token == "" or taken_over or reopened then
        local cur_state = redis.call("HGET", KEYS[1], "state") or "closed"
        local cur_until = tonumber(redis.call("HGET", KEYS[1], "open_until_ms")) or 0
        return {cur_state, cur_until}
    end
    redis.call("DEL", KEYS[3])
end

if is_success then
    if was_probe then
        -- Probe succeeded: close the breaker and clear the old failure window.
        redis.call("HSET", KEYS[1], "state", "closed", "open_count", 0, "open_until_ms", 0)
        redis.call("EXPIRE", KEYS[1], 600)
        redis.call("DEL", KEYS[2])
        redis.call("ZADD", KEYS[2], now_ms, event_id .. ":ok")
        redis.call("EXPIRE", KEYS[2], 60)
        return {"closed", 0}
    end

    redis.call("ZADD", KEYS[2], now_ms, event_id .. ":ok")
    redis.call("ZREMRANGEBYSCORE", KEYS[2], "-inf", now_ms - WINDOW_MS)
    redis.call("EXPIRE", KEYS[2], 60)
    local cur_state = redis.call("HGET", KEYS[1], "state") or "closed"
    local cur_until = tonumber(redis.call("HGET", KEYS[1], "open_until_ms")) or 0
    return {cur_state, cur_until}
end

-- Failure path
redis.call("ZADD", KEYS[2], now_ms, event_id .. ":fail")
redis.call("ZREMRANGEBYSCORE", KEYS[2], "-inf", now_ms - WINDOW_MS)
redis.call("EXPIRE", KEYS[2], 60)

if was_probe then
    -- Half-open probe failed: re-open and double the wait (20 s -> 40 s -> 80 s -> 120 s max).
    local prev_count = tonumber(redis.call("HGET", KEYS[1], "open_count")) or 1
    local open_count = prev_count + 1
    local wait_ms = BASE_OPEN_MS * (2 ^ (open_count - 1))
    if wait_ms > MAX_OPEN_MS then
        wait_ms = MAX_OPEN_MS
    end
    if retry_after_ms > wait_ms then
        wait_ms = retry_after_ms
    end
    local open_until = now_ms + wait_ms
    redis.call("HSET", KEYS[1], "state", "open", "open_count", open_count, "open_until_ms", open_until)
    redis.call("EXPIRE", KEYS[1], 600)
    return {"open", open_until}
end

local cur_state = redis.call("HGET", KEYS[1], "state") or "closed"
local cur_until = tonumber(redis.call("HGET", KEYS[1], "open_until_ms")) or 0
if cur_state == "open" then
    return {"open", cur_until}
end

-- Count failures in the 30 s window: open if >= 5 failures AND >= 50% failures.
local members = redis.call("ZRANGE", KEYS[2], 0, -1)
local total = #members
local failures = 0
for i = 1, total do
    if string.sub(members[i], -5) == ":fail" then
        failures = failures + 1
    end
end

if failures >= MIN_FAILURES and (failures * 2) >= total then
    local wait_ms = BASE_OPEN_MS
    if retry_after_ms > wait_ms then
        wait_ms = retry_after_ms
    end
    local open_until = now_ms + wait_ms
    redis.call("HSET", KEYS[1], "state", "open", "open_count", 1, "open_until_ms", open_until)
    redis.call("EXPIRE", KEYS[1], 600)
    return {"open", open_until}
end

return {"closed", 0}
