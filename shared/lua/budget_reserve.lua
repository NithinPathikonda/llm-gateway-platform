-- Atomic budget reservation (used for both team monthly budgets and platform daily cap).
-- Used by gateway/budget.py before calling any provider. Runs in Lua so parallel requests
-- cannot race past the team or platform spending limit.
-- KEYS[1]: settled INR key  (bud:{team}:{yyyymm}:inr)
-- KEYS[2]: settled tok key  (bud:{team}:{yyyymm}:tok)
-- KEYS[3]: reservations hash (bud:{team}:{yyyymm}:res)
-- ARGV[1]: optional now_ms override (empty string -> Redis server TIME)
-- ARGV[2]: reservation_id
-- ARGV[3]: reserve_inr (integer micro-INR)
-- ARGV[4]: reserve_tok (integer tokens)
-- ARGV[5]: inr_limit (integer micro-INR, -1 if unlimited)
-- ARGV[6]: tok_limit (integer tokens, -1 if unlimited)
-- ARGV[7]: reservation TTL in ms (300000 = 5 minutes)
-- ARGV[8]: key TTL in seconds
-- ARGV[9]: require_initialized ("1" for team monthly keys, "0" for platform daily cap)
--
-- Returns:
--   {-1, 0, 0, 0, 0, 0}                                -> missing key, rebuild from traces
--   {0, 1, used_inr, used_tok, settled_inr, settled_tok} -> rupee budget exceeded
--   {0, 2, used_inr, used_tok, settled_inr, settled_tok} -> token budget exceeded
--   {1, 0, new_used_inr, new_used_tok, settled_inr, settled_tok} -> reserved

local now_ms
if ARGV[1] ~= "" then
    now_ms = tonumber(ARGV[1])
else
    local t = redis.call("TIME")
    now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
end

local res_id = ARGV[2]
local reserve_inr = tonumber(ARGV[3]) or 0
local reserve_tok = tonumber(ARGV[4]) or 0
local inr_limit = tonumber(ARGV[5]) or -1
local tok_limit = tonumber(ARGV[6]) or -1
local res_ttl_ms = tonumber(ARGV[7]) or 300000
local key_ttl_s = tonumber(ARGV[8]) or 2592000
local require_init = tonumber(ARGV[9]) == 1

if require_init and redis.call("EXISTS", KEYS[1]) == 0 then
    return {-1, 0, 0, 0, 0, 0}
end

local settled_inr = tonumber(redis.call("GET", KEYS[1])) or 0
local settled_tok = tonumber(redis.call("GET", KEYS[2])) or 0

-- Drop expired reservations and sum live ones.
local open_inr = 0
local open_tok = 0
local entries = redis.call("HGETALL", KEYS[3])
for i = 1, #entries, 2 do
    local field = entries[i]
    local val = entries[i + 1]
    local exp_s, inr_s, tok_s = string.match(val, "^(%d+):(%d+):(%d+)$")
    local exp_ms = tonumber(exp_s) or 0
    if exp_ms <= now_ms then
        redis.call("HDEL", KEYS[3], field)
    else
        open_inr = open_inr + (tonumber(inr_s) or 0)
        open_tok = open_tok + (tonumber(tok_s) or 0)
    end
end

local used_inr = settled_inr + open_inr
local used_tok = settled_tok + open_tok

if inr_limit >= 0 and (used_inr + reserve_inr) > inr_limit then
    return {0, 1, used_inr, used_tok, settled_inr, settled_tok}
end

if tok_limit >= 0 and (used_tok + reserve_tok) > tok_limit then
    return {0, 2, used_inr, used_tok, settled_inr, settled_tok}
end

local expiry_ms = now_ms + res_ttl_ms
-- Store the original strings: Lua would write very large numbers as "2e+14".
redis.call("HSET", KEYS[3], res_id, string.format("%.0f", expiry_ms) .. ":" .. ARGV[3] .. ":" .. ARGV[4])
if redis.call("EXISTS", KEYS[1]) == 0 then
    redis.call("SET", KEYS[1], "0")
end
if redis.call("EXISTS", KEYS[2]) == 0 then
    redis.call("SET", KEYS[2], "0")
end
redis.call("EXPIRE", KEYS[1], key_ttl_s)
redis.call("EXPIRE", KEYS[2], key_ttl_s)
redis.call("EXPIRE", KEYS[3], key_ttl_s)

return {1, 0, used_inr + reserve_inr, used_tok + reserve_tok, settled_inr, settled_tok}
