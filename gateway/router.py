"""Fallback routing with a circuit breaker whose state lives in Redis.

Providers are tried in order. A retryable failure (timeout, 429, 5xx) moves on
to the next provider; a bad request (400) is returned to the client at once.

Circuit breaker, per provider:
  closed     normal; every request may use it
  open       after 3 retryable failures in a row it is skipped for 30 s, so requests
             don't wait for timeouts from a provider that is down
  half-open  after the 30 s exactly one request (the probe) is let through. Success
             closes the circuit; failure opens it for another 30 s.

The state is in Redis, not in process memory, so every gateway instance (or every
serverless function) sees the same breaker. Each change is one Lua script, so two
instances can't both claim the single half-open probe.
"""

import time

import httpx

from .providers import ProviderError

FAILURES_TO_OPEN = 3
OPEN_SECONDS = 30.0

# Returns 0 = skip (open, or a probe is already running), 1 = closed, 2 = you are the probe.
ACQUIRE = """
local failures = tonumber(redis.call('HGET', KEYS[1], 'failures') or '0')
local open_until = tonumber(redis.call('HGET', KEYS[1], 'open_until') or '0')
local now = tonumber(ARGV[1])
if now < open_until then return 0 end
if failures >= tonumber(ARGV[2]) then
  -- half-open: claim the probe and hold the circuit shut for other requests meanwhile
  redis.call('HSET', KEYS[1], 'open_until', now + tonumber(ARGV[3]))
  return 2
end
return 1
"""

FAILURE = """
local failures = redis.call('HINCRBY', KEYS[1], 'failures', 1)
if failures >= tonumber(ARGV[2]) then
  redis.call('HSET', KEYS[1], 'open_until', tonumber(ARGV[1]) + tonumber(ARGV[3]))
end
redis.call('EXPIRE', KEYS[1], 86400)
return failures
"""


class AllProvidersFailed(Exception):
    pass


class Breakers:
    def __init__(self, redis, clock=time.time):
        self.redis, self.clock = redis, clock
        self._acquire = redis.register_script(ACQUIRE)
        self._failure = redis.register_script(FAILURE)

    def _now_ms(self):
        return int(self.clock() * 1000)

    @staticmethod
    def key(name):
        return f"breaker:{name}"

    async def acquire(self, name, probe_ms):
        return await self._acquire(keys=[self.key(name)], args=[self._now_ms(), FAILURES_TO_OPEN, probe_ms])

    async def failure(self, name):
        await self._failure(keys=[self.key(name)], args=[self._now_ms(), FAILURES_TO_OPEN, int(OPEN_SECONDS * 1000)])

    async def success(self, name):
        await self.redis.delete(self.key(name))

    async def status(self, names):
        pipe = self.redis.pipeline()
        for n in names:
            pipe.hmget(self.key(n), "failures", "open_until")
        rows = await pipe.execute()
        now = self._now_ms()
        out = {}
        for n, (failures, open_until) in zip(names, rows):
            failures, open_until = int(failures or 0), int(open_until or 0)
            if failures < FAILURES_TO_OPEN:
                state = "closed"
            elif now < open_until:
                state = "open"
            else:
                state = "half-open"
            out[n] = {"state": state, "failures_in_a_row": failures,
                      "retry_in_s": round(max(0, open_until - now) / 1000, 1) if state == "open" else 0}
        return out


class Router:
    def __init__(self, providers, timeout, redis, clock=time.time):
        self.providers = providers          # list of (ProviderConfig, provider)
        self.timeout = timeout
        self.breakers = Breakers(redis, clock)

    async def chat(self, body):
        """Returns (response, provider_config, attempts list)."""
        attempts = []
        probe_ms = int((self.timeout + 1) * 1000)
        for cfg, provider in self.providers:
            if await self.breakers.acquire(cfg.name, probe_ms) == 0:
                attempts.append({"provider": cfg.name, "skipped": "circuit open"})
                continue
            try:
                resp = await provider.chat(body, self.timeout)
            except ProviderError as e:
                attempts.append({"provider": cfg.name, "error": str(e)})
                if not e.retryable:
                    # The provider answered; the request was bad. That says nothing about the
                    # provider's health, so it must not count towards opening the circuit.
                    await self.breakers.success(cfg.name)
                    raise
                await self.breakers.failure(cfg.name)
                continue
            except (httpx.TimeoutException, httpx.TransportError) as e:
                await self.breakers.failure(cfg.name)
                attempts.append({"provider": cfg.name, "error": f"{type(e).__name__}"})
                continue
            await self.breakers.success(cfg.name)
            attempts.append({"provider": cfg.name, "ok": True})
            return resp, cfg, attempts
        raise AllProvidersFailed(attempts)
