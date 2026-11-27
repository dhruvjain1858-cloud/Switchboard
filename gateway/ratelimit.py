"""Token-based rate limiting in Redis.

Why tokens, not requests: one long prompt can cost 100x a short one, so
"60 requests per minute" doesn't control cost. We limit tokens per minute.

How it works (fixed one-minute windows):
1. Before calling the LLM we don't know the real token count yet, so we
   *reserve* an estimate: prompt characters / 4 + max_tokens.
2. A Lua script checks and adds the reservation in one atomic step. Redis runs
   scripts one at a time, so two gateway servers can't both read "under the
   limit" and both let a request through (a race a separate GET then INCRBY has).
3. After the reply we *settle*: add (actual - estimate), which is usually negative.

The counter lives in Redis, so every gateway instance shares the same limit.
"""

import math
import time

RESERVE = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
local cost = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
if current + cost > limit then
  return -1
end
redis.call('INCRBY', KEYS[1], cost)
redis.call('EXPIRE', KEYS[1], 120)
return current + cost
"""


def estimate_tokens(body: dict) -> int:
    chars = sum(len(str(m.get("content", ""))) for m in body.get("messages", []))
    return math.ceil(chars / 4) + int(body.get("max_tokens") or 256)


class RateLimiter:
    def __init__(self, redis, tokens_per_minute, clock=time.time):
        self.redis, self.limit, self.clock = redis, tokens_per_minute, clock
        self._reserve = redis.register_script(RESERVE)

    def _key(self, client):
        return f"rl:{client}:{int(self.clock() // 60)}"

    async def reserve(self, client, tokens):
        """Returns (allowed, key, seconds_until_reset)."""
        key = self._key(client)
        used = await self._reserve(keys=[key], args=[tokens, self.limit])
        retry_after = 60 - int(self.clock() % 60)
        return used != -1, key, retry_after

    async def settle(self, key, estimated, actual):
        if actual != estimated:
            await self.redis.incrby(key, actual - estimated)
