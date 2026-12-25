-- Atomic budget settlement: remove reservation and add real spend exactly once.
-- Used by gateway/budget.py in finally blocks after every call. Checking HDEL first makes
-- retries idempotent so a reservation is never charged twice.
-- KEYS[1]: settled INR key  (bud:{team}:{yyyymm}:inr)
-- KEYS[2]: settled tok key  (bud:{team}:{yyyymm}:tok)
-- KEYS[3]: reservations hash (bud:{team}:{yyyymm}:res)
-- ARGV[1]: reservation_id
-- ARGV[2]: actual_inr (integer micro-INR)
-- ARGV[3]: actual_tok (integer tokens)
-- ARGV[4]: key TTL in seconds
--
-- Returns: {settled (0|1), new_settled_inr, new_settled_tok}

local res_id = ARGV[1]
local actual_inr = tonumber(ARGV[2]) or 0
local actual_tok = tonumber(ARGV[3]) or 0
local key_ttl_s = tonumber(ARGV[4]) or 2592000

local removed = redis.call("HDEL", KEYS[3], res_id)
if removed == 0 then
    local cur_inr = tonumber(redis.call("GET", KEYS[1])) or 0
    local cur_tok = tonumber(redis.call("GET", KEYS[2])) or 0
    return {0, cur_inr, cur_tok}
end

local new_inr = redis.call("INCRBY", KEYS[1], actual_inr)
local new_tok = redis.call("INCRBY", KEYS[2], actual_tok)
redis.call("EXPIRE", KEYS[1], key_ttl_s)
redis.call("EXPIRE", KEYS[2], key_ttl_s)

return {1, new_inr, new_tok}
