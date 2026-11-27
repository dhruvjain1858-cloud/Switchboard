"""Fallback routing with a simple circuit breaker.

Providers are tried in order. A retryable failure (timeout, 429, 5xx) moves on
to the next provider; a bad request (400) is returned to the client at once.

Circuit breaker: after 3 failures in a row a provider is skipped for 30 s, so
we don't make every request wait for a timeout from a provider that is down.
After the 30 s, one request is allowed through to test it again.
"""

import time

import httpx

from .providers import ProviderError

FAILURES_TO_OPEN = 3
OPEN_SECONDS = 30.0


class AllProvidersFailed(Exception):
    pass


class Breaker:
    def __init__(self):
        self.failures = 0
        self.open_until = 0.0

    def available(self, now):
        return now >= self.open_until

    def success(self):
        self.failures, self.open_until = 0, 0.0

    def failure(self, now):
        self.failures += 1
        if self.failures >= FAILURES_TO_OPEN:
            self.open_until = now + OPEN_SECONDS


class Router:
    def __init__(self, providers, timeout, clock=time.monotonic):
        self.providers = providers          # list of (ProviderConfig, provider)
        self.timeout = timeout
        self.clock = clock
        self.breakers = {cfg.name: Breaker() for cfg, _ in providers}

    async def chat(self, body):
        """Returns (response, provider_config, attempts list)."""
        attempts = []
        for cfg, provider in self.providers:
            breaker = self.breakers[cfg.name]
            if not breaker.available(self.clock()):
                attempts.append({"provider": cfg.name, "skipped": "circuit open"})
                continue
            try:
                resp = await provider.chat(body, self.timeout)
            except ProviderError as e:
                breaker.failure(self.clock())
                attempts.append({"provider": cfg.name, "error": str(e)})
                if not e.retryable:
                    raise
                continue
            except (httpx.TimeoutException, httpx.TransportError) as e:
                breaker.failure(self.clock())
                attempts.append({"provider": cfg.name, "error": f"{type(e).__name__}"})
                continue
            breaker.success()
            attempts.append({"provider": cfg.name, "ok": True})
            return resp, cfg, attempts
        raise AllProvidersFailed(attempts)
