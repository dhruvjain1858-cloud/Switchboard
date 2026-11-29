"""The gateway service.

    POST /v1/chat/completions   OpenAI-compatible; point any OpenAI SDK at the gateway
    GET  /stats                 requests, cache hits, provider calls/failures, tokens, cost
    GET  /healthz

Request flow:
    auth -> rate limit (reserve tokens) -> cache -> providers with fallback
         -> settle real token usage -> store in cache -> respond

Every response carries headers saying what happened:
    x-gateway-cache: exact | semantic | miss | skip     x-gateway-provider: <name>
"""

import time
from contextlib import asynccontextmanager

import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse

from .cache import ResponseCache, cacheable
from .config import Settings, load_settings
from .embeddings import ApiEmbedder, HashEmbedder
from .providers import ProviderError, make_provider
from .ratelimit import RateLimiter, estimate_tokens
from .router import AllProvidersFailed, Router


def create_app(settings: Settings = None, *, redis=None, http=None) -> FastAPI:
    """Tests pass their own redis (fakeredis) and http (httpx with a mock transport)."""

    @asynccontextmanager
    async def lifespan(app):
        s = settings or load_settings()
        r = redis or aioredis.from_url(s.redis_url)
        client = http or httpx.AsyncClient()
        embedder = (HashEmbedder() if s.embeddings.get("kind") == "hash" else
                    ApiEmbedder(client, s.embeddings["base_url"], s.embeddings["model"],
                                s.embeddings.get("api_key", "")))
        app.state.settings = s
        app.state.redis = r
        app.state.router = Router([(cfg, make_provider(cfg, client)) for cfg in s.providers],
                                  s.provider_timeout)
        app.state.limiter = RateLimiter(r, s.tokens_per_minute)
        app.state.cache = ResponseCache(r, embedder, s.cache_ttl, s.semantic_threshold)
        app.state.prices = {cfg.name: (cfg.price_in, cfg.price_out) for cfg in s.providers}
        yield
        if http is None:
            await client.aclose()

    app = FastAPI(title="LLM Gateway", lifespan=lifespan)

    async def count(r, *fields, by=1):
        # Stats live in Redis so they add up across all gateway instances.
        pipe = r.pipeline()
        for f in fields:
            pipe.hincrbyfloat("stats", f, by)
        await pipe.execute()

    def check_key(st, authorization: str) -> str:
        client = authorization.removeprefix("Bearer ").strip()
        if st.settings.client_keys and client not in st.settings.client_keys:
            raise HTTPException(401, "invalid gateway key")
        return client

    @app.post("/v1/chat/completions")
    async def chat(request: Request, authorization: str = Header(default="")):
        st = request.app.state
        client = check_key(st, authorization)

        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "request body must be valid JSON")
        if not isinstance(body, dict):
            raise HTTPException(400, "request body must be a JSON object")
        if body.get("stream"):
            raise HTTPException(400, "streaming is not supported by this gateway")
        if not body.get("messages"):
            raise HTTPException(400, "messages is required")

        started = time.perf_counter()
        await count(st.redis, "requests")

        # 1. Rate limit: reserve an estimate now, correct it after the reply.
        estimate = estimate_tokens(body)
        allowed, rl_key, retry_after = await st.limiter.reserve(client or "anonymous", estimate)
        if not allowed:
            await count(st.redis, "rate_limited")
            return JSONResponse({"error": "token rate limit exceeded"}, status_code=429,
                                headers={"retry-after": str(retry_after)})

        # 2. Cache.
        use_cache = cacheable(body)
        if use_cache:
            try:
                cached, kind = await st.cache.get(body)
            except Exception:                        # e.g. the embeddings API is down
                cached, kind, use_cache = None, None, False
                await count(st.redis, "cache_errors")
            if cached:
                await st.limiter.settle(rl_key, estimate, 0)   # a cache hit costs no tokens
                await count(st.redis, f"cache_{kind}")
                saved = cached.get("usage", {})
                await count(st.redis, "tokens_saved", by=saved.get("total_tokens", 0))
                return JSONResponse(cached, headers={
                    "x-gateway-cache": kind, "x-gateway-provider": "cache",
                    "x-gateway-ms": f"{(time.perf_counter() - started) * 1000:.1f}"})
            if use_cache:
                await count(st.redis, "cache_miss")

        # 3. Providers, with fallback.
        try:
            response, cfg, attempts = await st.router.chat(body)
        except ProviderError as e:                         # bad request: same answer from every provider
            await st.limiter.settle(rl_key, estimate, 0)
            raise HTTPException(400, str(e))
        except AllProvidersFailed as e:
            await st.limiter.settle(rl_key, estimate, 0)
            await count(st.redis, "all_failed")
            return JSONResponse({"error": "all providers failed", "attempts": e.args[0]}, status_code=503)

        for a in attempts:
            if "error" in a:
                await count(st.redis, f"provider_failures:{a['provider']}")
        await count(st.redis, f"provider_calls:{cfg.name}")
        if len(attempts) > 1:
            await count(st.redis, "fallbacks")

        # 4. Settle real usage and record cost.
        usage = response.get("usage", {})
        actual = int(usage.get("total_tokens", estimate))
        await st.limiter.settle(rl_key, estimate, actual)
        p_in, p_out = st.prices.get(cfg.name, (0, 0))
        cost = (usage.get("prompt_tokens", 0) * p_in + usage.get("completion_tokens", 0) * p_out) / 1e6
        await count(st.redis, "tokens_used", by=actual)
        await count(st.redis, "cost_usd", by=cost)

        if use_cache:
            try:
                await st.cache.put(body, response)
            except Exception:
                await count(st.redis, "cache_errors")
        return JSONResponse(response, headers={
            "x-gateway-cache": "miss" if use_cache else "skip", "x-gateway-provider": cfg.name,
            "x-gateway-ms": f"{(time.perf_counter() - started) * 1000:.1f}"})

    @app.get("/stats")
    async def stats(request: Request, authorization: str = Header(default="")):
        # Usage and cost data is only for holders of a gateway key.
        check_key(request.app.state, authorization)
        raw = await request.app.state.redis.hgetall("stats")
        data = {k.decode(): float(v) for k, v in raw.items()}
        hits = data.get("cache_exact", 0) + data.get("cache_semantic", 0)
        looked_up = hits + data.get("cache_miss", 0)
        data["cache_hit_rate"] = round(hits / looked_up, 3) if looked_up else 0.0
        return data

    @app.get("/healthz")
    async def healthz(request: Request):
        await request.app.state.redis.ping()
        return {"ok": True}

    return app


app = create_app()   # for `uvicorn gateway.app:app`; settings load at startup
