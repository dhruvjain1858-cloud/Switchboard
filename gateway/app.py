"""The gateway service.

    POST /v1/chat/completions   OpenAI-compatible; point any OpenAI SDK at the gateway
    GET  /stats                 requests, cache hits, provider calls/failures, tokens, cost (needs a key)
    GET  /providers             each provider's model and circuit-breaker state (needs a key)
    GET  /healthz
    GET  /                      the control room dashboard (web/)

Demo mode only (SWITCHBOARD_DEMO=1, see gateway/demo.py):
    GET  /demo/state            stats, providers and the last requests in one call
    POST /demo/faults           put a simulated provider into a fault for 60 s
    GET  /demo/reset            clear counters, cache and faults (daily cron)

Request flow:
    auth -> rate limit (reserve tokens) -> cache -> providers with fallback
         -> settle real token usage -> store in cache -> respond

Every response carries headers saying what happened:
    x-gateway-cache: exact | semantic | miss | skip     x-gateway-provider: <name>
"""

import asyncio
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import redis.asyncio as aioredis
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from . import demo
from .cache import ResponseCache, cacheable
from .config import Settings, load_settings
from .embeddings import ApiEmbedder, HashEmbedder
from .providers import ProviderError, make_provider
from .ratelimit import RateLimiter, estimate_tokens
from .router import AllProvidersFailed, Router

WEB = Path(__file__).resolve().parent.parent / "web"
LOG_SIZE = 40


def create_app(settings: Settings = None, *, redis=None, http=None) -> FastAPI:
    """Tests pass their own redis (fakeredis) and http (httpx with a mock transport)."""

    async def ensure_state(app):
        # Built on first use rather than only at startup: serverless platforms may not run
        # startup hooks, and may serve later requests on a new event loop. Redis and HTTP
        # clients belong to one loop, so they are rebuilt if the loop changes.
        loop = asyncio.get_running_loop()
        if getattr(app.state, "loop", None) is loop:
            return app.state
        s = settings or load_settings()
        r = redis or aioredis.from_url(s.redis_url, socket_timeout=5, socket_connect_timeout=5)
        client = http or httpx.AsyncClient()
        embedder = (HashEmbedder() if s.embeddings.get("kind") == "hash" else
                    ApiEmbedder(client, s.embeddings["base_url"], s.embeddings["model"],
                                s.embeddings.get("api_key", "")))
        providers = [(cfg, demo.SimulatedProvider(cfg, r) if cfg.kind == "simulated" else make_provider(cfg, client))
                     for cfg in s.providers]
        app.state.settings = s
        app.state.redis = r
        app.state.http = client
        app.state.router = Router(providers, s.provider_timeout, r)
        app.state.limiter = RateLimiter(r, s.tokens_per_minute)
        app.state.cache = ResponseCache(r, embedder, s.cache_ttl, s.semantic_threshold)
        app.state.prices = {cfg.name: (cfg.price_in, cfg.price_out) for cfg in s.providers}
        app.state.loop = loop
        return app.state

    @asynccontextmanager
    async def lifespan(app):
        await ensure_state(app)
        yield
        if http is None:
            await app.state.http.aclose()

    app = FastAPI(title="Switchboard LLM Gateway", lifespan=lifespan)

    @app.exception_handler(RedisConnectionError)
    @app.exception_handler(RedisTimeoutError)
    async def redis_down(request, exc):
        return JSONResponse({"error": "Redis is not reachable. Set REDIS_URL to a running Redis."}, status_code=503)

    async def count(r, *fields, by=1):
        # Stats live in Redis so they add up across all gateway instances.
        pipe = r.pipeline()
        for f in fields:
            pipe.hincrbyfloat("stats", f, by)
        await pipe.execute()

    async def log(st, body, client, started, status, **fields):
        # Demo only: a real gateway should not keep users' prompts.
        if not st.settings.demo:
            return
        question = str((body.get("messages") or [{}])[-1].get("content", ""))[:90]
        entry = {"at": round(time.time(), 2), "client": demo.DEMO_KEYS.get(client, client), "question": question,
                 "status": status, "ms": round((time.perf_counter() - started) * 1000), **fields}
        pipe = st.redis.pipeline()
        pipe.lpush("log", json.dumps(entry))
        pipe.ltrim("log", 0, LOG_SIZE - 1)
        await pipe.execute()

    def check_key(st, authorization: str) -> str:
        client = authorization.removeprefix("Bearer ").strip()
        if st.settings.client_keys and client not in st.settings.client_keys:
            raise HTTPException(401, "invalid gateway key")
        return client

    @app.post("/v1/chat/completions")
    async def chat(request: Request, authorization: str = Header(default="")):
        st = await ensure_state(request.app)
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

        if st.settings.demo:
            day = f"demo:requests:{time.strftime('%Y-%m-%d', time.gmtime())}"
            n = await st.redis.incr(day)
            if n == 1:
                await st.redis.expire(day, 2 * 86400)
            if n > demo.DAILY_REQUEST_CAP:
                return JSONResponse({"error": "the public demo has reached today's request limit; it resets at 00:00 UTC"},
                                    status_code=429)

        started = time.perf_counter()
        await count(st.redis, "requests")

        # 1. Rate limit: reserve an estimate now, correct it after the reply.
        estimate = estimate_tokens(body)
        allowed, rl_key, retry_after = await st.limiter.reserve(client or "anonymous", estimate)
        if not allowed:
            await count(st.redis, "rate_limited")
            await log(st, body, client, started, 429, outcome="rate limited", retry_after=retry_after)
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
                await log(st, body, client, started, 200, outcome=f"{kind} cache hit", cache=kind, tokens=0)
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
            await log(st, body, client, started, 503, outcome="all providers failed", attempts=e.args[0])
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
        await log(st, body, client, started, 200, outcome=f"answered by {cfg.name}", provider=cfg.name,
                  cache="miss" if use_cache else "skip", attempts=attempts, tokens=actual)
        return JSONResponse(response, headers={
            "x-gateway-cache": "miss" if use_cache else "skip", "x-gateway-provider": cfg.name,
            "x-gateway-ms": f"{(time.perf_counter() - started) * 1000:.1f}"})

    async def read_stats(r):
        raw = await r.hgetall("stats")
        data = {k.decode(): float(v) for k, v in raw.items()}
        hits = data.get("cache_exact", 0) + data.get("cache_semantic", 0)
        looked_up = hits + data.get("cache_miss", 0)
        data["cache_hit_rate"] = round(hits / looked_up, 3) if looked_up else 0.0
        return data

    async def read_providers(st):
        names = [cfg.name for cfg in st.settings.providers]
        breakers = await st.router.breakers.status(names)
        faults = {}
        if st.settings.demo:
            pipe = st.redis.pipeline()
            for n in names:
                pipe.get(demo.fault_key(n))
                pipe.pttl(demo.fault_key(n))
            res = await pipe.execute()
            for i, n in enumerate(names):
                f, ttl = res[2 * i], res[2 * i + 1]
                faults[n] = {"fault": f.decode() if f else None, "fault_clears_in_s": round(max(ttl, 0) / 1000) if f else 0}
        return [{"name": cfg.name, "model": cfg.model, "order": i + 1, **breakers[cfg.name], **faults.get(cfg.name, {})}
                for i, cfg in enumerate(st.settings.providers)]

    @app.get("/stats")
    async def stats(request: Request, authorization: str = Header(default="")):
        # Usage and cost data is only for holders of a gateway key.
        st = await ensure_state(request.app)
        check_key(st, authorization)
        return await read_stats(st.redis)

    @app.get("/providers")
    async def providers(request: Request, authorization: str = Header(default="")):
        st = await ensure_state(request.app)
        check_key(st, authorization)
        return await read_providers(st)

    @app.get("/healthz")
    async def healthz(request: Request):
        st = await ensure_state(request.app)
        await st.redis.ping()
        return {"ok": True, "demo": st.settings.demo}

    # ---------- demo endpoints ----------

    async def demo_state(request):
        st = await ensure_state(request.app)
        if not st.settings.demo:
            raise HTTPException(404, "demo mode is off")
        return st

    @app.get("/demo/state")
    async def state(request: Request):
        st = await demo_state(request)
        pipe = st.redis.pipeline()
        pipe.lrange("log", 0, LOG_SIZE - 1)
        pipe.get("demo:since")
        pipe.get(f"demo:requests:{time.strftime('%Y-%m-%d', time.gmtime())}")
        log_rows, since, today = await pipe.execute()
        return {
            "stats": await read_stats(st.redis),
            "providers": await read_providers(st),
            "log": [json.loads(x) for x in log_rows],
            "since": float(since) if since else None,
            "requests_today": int(today or 0), "daily_cap": demo.DAILY_REQUEST_CAP,
            "tokens_per_minute": st.settings.tokens_per_minute,
            "timeout_s": st.settings.provider_timeout,
            "clients": demo.DEMO_KEYS, "questions": [q for q, _ in demo.FAQ],
        }

    @app.post("/demo/faults")
    async def set_fault(request: Request):
        st = await demo_state(request)
        body = await request.json()
        name, mode = body.get("provider"), body.get("mode")
        if name not in {cfg.name for cfg in st.settings.providers}:
            raise HTTPException(400, "unknown provider")
        if mode == "healthy":
            await st.redis.delete(demo.fault_key(name))
        elif mode in demo.FAULTS:
            await st.redis.set(demo.fault_key(name), mode, ex=demo.FAULT_SECONDS)
        else:
            raise HTTPException(400, f"mode must be healthy or one of {', '.join(demo.FAULTS)}")
        return {"provider": name, "mode": mode}

    @app.get("/demo/reset")
    async def reset(request: Request):
        st = await demo_state(request)
        secret = os.environ.get("CRON_SECRET")
        by_cron = bool(secret) and request.headers.get("authorization") == f"Bearer {secret}"
        if not by_cron and not await st.redis.set("demo:reset-lock", 1, nx=True, ex=600):
            raise HTTPException(429, "the demo was reset less than 10 minutes ago")
        keys = ["stats", "log"]
        for pattern in ("breaker:*", "sim:fault:*", "cache:*", "rl:*"):
            keys += [k async for k in st.redis.scan_iter(match=pattern, count=500)]
        if keys:
            await st.redis.delete(*keys)
        await st.redis.set("demo:since", time.time())
        return {"reset": True, "keys_cleared": len(keys)}

    if WEB.is_dir():
        app.mount("/", StaticFiles(directory=WEB, html=True), name="dashboard")
    return app


app = create_app()   # for `uvicorn gateway.app:app`; settings load on the first request
