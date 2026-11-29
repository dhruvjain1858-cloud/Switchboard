# Switchboard — LLM Gateway

Switchboard is a small, self-hosted gateway that sits between your apps and LLM providers (OpenAI-compatible APIs
such as OpenAI, Groq and Ollama, plus Claude). Apps call one OpenAI-compatible endpoint; the gateway
adds the things every team ends up building around LLM calls:

* **Fallback:** if the primary provider times out, rate-limits you or returns a 5xx, the next one answers.
* **Circuit breaker, shared in Redis:** a provider that fails 3 times in a row is skipped for 30 s, then exactly one
  request tests it. Every gateway instance sees the same breaker.
* **Token-based rate limiting** per client key, in Redis, so it holds across many gateway instances.
* **Two-level cache:** exact match, plus a **semantic cache** that recognises the same question typed differently.
* **Usage and cost tracking** at `/stats`, breaker state at `/providers`.
* **Control room:** a live page showing each request's route, with switches to break a provider and watch the gateway recover.

**Live demo:** [switchboard-theta-two.vercel.app](https://switchboard-theta-two.vercel.app). The gateway and Redis are real; the three providers are simulated, so the
public demo never calls or pays for a real model. Knock a provider offline, send a burst, flood the batch job's
token limit, and watch the route diagram and the breaker lamps.

![Control room](docs/control-room.png)

```
client ──► auth ──► rate limit ──► cache ──hit──► response   (~10 ms, 0 tokens)
                    (reserve)        │miss
                                     ▼
                           primary ──fail──► backup ──fail──► 503
                                     │ok
                                     ▼
                     settle real tokens ─► store in cache ─► response
```

Every response says what happened: `x-gateway-cache: exact | semantic | miss | skip` and `x-gateway-provider`.

## Results

Load test (`python loadtest/run.py`): 600 requests, 20 concurrent, from 150 distinct customer-support
questions with repeats and re-typed variants. The primary fake provider takes ~300 ms and **fails 15% of
calls**; the backup takes ~500 ms. Both providers are local fakes, so the numbers measure the gateway,
not a real LLM.

| | cache off | cache on |
|---|---|---|
| successful requests | 600 / 600 | 600 / 600 |
| upstream LLM calls | 600 | **154–156** (−74%) |
| tokens billed | 77,609 | **about 20,000** (−74%) |
| latency p50 / p95 | 322 / 843 ms | **14 / 404 ms** |
| throughput | 51 req/s | 160 req/s |
| wrong cached answers | – | **0** |

The fallback absorbed every primary failure (about 80 fallbacks per run with the cache off), so no request
failed. Exact counts vary slightly between runs because concurrent identical requests can both miss the cache.
How much the cache saves depends entirely on how repetitive real traffic is. FAQ-style bots repeat a lot,
while open-ended chat repeats very little.

**Choosing the semantic threshold.** The load test checks that each cached answer belongs to the question
that was asked:

| threshold | hit rate | wrong answers |
|---|---|---|
| 0.60 | 91% | 210 |
| **0.92** (default) | 74% | 0 |

A loose threshold looks great on hit rate while serving answers to different questions. That is why the
default is strict, and why the load test measures correctness and not only hits.

## Design decisions

| Decision | Why |
|---|---|
| Limit **tokens**, not requests | One long prompt can cost 100× a short one; request counts don't control cost. |
| Reserve an estimate, then **settle** the real usage | Real token counts are only known after the reply. Reserving `chars/4 + max_tokens` blocks overspending; settling refunds the unused part. |
| Rate-limit check in a **Redis Lua script** | Check-and-add happens atomically, so two gateway instances can't both see "under limit" and both let a request through. |
| Cache only when **temperature = 0** | With temperature > 0 the caller wants varied answers; a stored one would be wrong. |
| Semantic entries keyed by **model + system prompt + earlier turns** | The same question in a different conversation or persona must not share an answer. |
| 400s are **not** retried on the backup | A malformed request fails everywhere; retrying only wastes time and money. A 400 also doesn't count against the provider's breaker: it answered, the request was bad. |
| Breaker state in **Redis, changed by Lua scripts** | With several instances (or serverless functions), in-memory breakers each relearn that a provider is down. In Redis they share one view, and the Lua script lets exactly one request claim the half-open probe. |
| Semantic search is a **brute-force numpy scan** over ≤1,000 vectors per group | ~1 ms, no extra infrastructure. Past a few thousand entries, use a vector index (Redis Stack or pgvector HNSW). |
| Stats in Redis hashes | Counters add up across all gateway instances. |
| The cache **fails open** | If Redis lookups or the embeddings API fail, the request skips the cache and still gets an answer; `cache_errors` in `/stats` shows it happened. A cache must never take the service down. |
| A broken provider response counts as a provider failure | A 200 with an HTML error page or no `choices` is retried on the next provider, not returned as a 500. |
| No keys, no start | Without `GATEWAY_KEYS` the gateway refuses to start (unless `GATEWAY_ALLOW_ANONYMOUS=1`), so a missing setting can't leave it open to anyone. |

**Known limits:** no streaming responses; two identical requests arriving at the same moment both miss the
cache and both call the provider (a lock per cache key would fix this); the offline `hash` embedder only
catches near-duplicates (case, punctuation, word order). For real paraphrases, use an embeddings API
(`EMBEDDINGS`, e.g. Ollama's `nomic-embed-text`, which is free and local).

## The public demo

`SWITCHBOARD_DEMO=1` (see [`gateway/demo.py`](gateway/demo.py)) swaps only the last hop for simulated providers that answer
a furniture store's support questions with realistic latency and real error codes (timeouts, 503, 429). Everything before
that is the production code path. Faults switch themselves off after 60 s, prompts are logged only in demo mode, and a
daily request cap keeps the free Redis plan within its monthly command allowance. The site runs on Vercel: the page in
`web/` is static, `api/index.py` serves the gateway as a serverless function, and Redis comes from Upstash.

```bash
SWITCHBOARD_DEMO=1 uvicorn gateway.app:app --port 8000   # then open http://localhost:8000
```

## Run it

```bash
pip install -r requirements-dev.txt
redis-server --daemonize yes          # or: docker compose up -d redis

export GATEWAY_KEYS=dev-key
export GROQ_API_KEY=...               # free tier at console.groq.com
export GATEWAY_PROVIDERS='[
  {"name": "groq", "kind": "openai", "base_url": "https://api.groq.com/openai/v1",
   "api_key_env": "GROQ_API_KEY", "model": "llama-3.3-70b-versatile"},
  {"name": "ollama", "kind": "openai", "base_url": "http://localhost:11434/v1", "model": "llama3.2"}
]'
uvicorn gateway.app:app --port 8000
```

```bash
curl localhost:8000/v1/chat/completions -H "authorization: Bearer dev-key" -H "content-type: application/json" \
  -d '{"model": "auto", "temperature": 0, "messages": [{"role": "user", "content": "What is a circuit breaker?"}]}' -i
curl localhost:8000/stats -H "authorization: Bearer dev-key"
```

### Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GATEWAY_KEYS` | – (required) | Comma-separated client keys. The gateway refuses to start without them. |
| `GATEWAY_ALLOW_ANONYMOUS` | unset | Set to `1` to run without keys (local experiments only). |
| `GATEWAY_PROVIDERS` | `[]` | JSON list of providers in fallback order (`name`, `kind`, `base_url`, `model`, `api_key_env`, optional prices). |
| `REDIS_URL` | `redis://localhost:6379/0` | Rate limits, cache, breakers and stats (`KV_URL` is also read). |
| `TOKENS_PER_MINUTE` | `20000` | Token budget per client key. |
| `CACHE_TTL_SECONDS` | `3600` | How long cached answers live. |
| `SEMANTIC_THRESHOLD` | `0.92` | Cosine similarity needed for a semantic cache hit. |
| `EMBEDDINGS` | `hash` | `hash` (offline, near-duplicates only) or an embeddings API config. |
| `PROVIDER_TIMEOUT_S` | `20` | Per-provider timeout before falling back. |
| `SWITCHBOARD_DEMO` | unset | `1` runs the public demo: simulated providers and the demo keys `demo-web` and `demo-batch`. |

Provider API keys are read from the environment variables named in `api_key_env`; they never go in the
config itself.

### Deployment

A real deployment holds provider keys, so it belongs inside your own network next to the apps that call it, never
on the public internet. The public demo is safe to expose only because its providers are simulated: there are no
keys behind it to spend. Run your own gateway privately (`docker compose up -d` starts only the Redis dependency; run the gateway itself with uvicorn as shown above).

Any OpenAI SDK works too: `OpenAI(base_url="http://localhost:8000/v1", api_key="dev-key")`.
All settings are documented in [`gateway/config.py`](gateway/config.py). CI runs the tests on every push.

## Tests

```bash
pytest                    # 41 tests; fakeredis + mocked providers, no keys or servers needed
python loadtest/run.py    # needs a local redis-server
```

## Code map

| File | What it does |
|---|---|
| `gateway/app.py` | FastAPI endpoints and the request flow |
| `gateway/router.py` | Fallback order and the Redis circuit breaker (Lua) |
| `gateway/providers.py` | OpenAI-compatible and Claude clients, error classification |
| `gateway/ratelimit.py` | Token rate limiting (Lua script) |
| `gateway/cache.py` | Exact and semantic cache |
| `gateway/embeddings.py` | Embeddings API client and the offline hash embedder |
| `gateway/demo.py` | Simulated providers and fault switches for the public demo |
| `web/` | The control room page (plain HTML, CSS and JS, no build step) |
| `api/index.py`, `vercel.json` | Vercel deployment of the demo |
| `loadtest/` | Fake providers and the load test |

Design ideas were informed by [monkway](https://github.com/monkfromearth/monkway) and other open-source
gateways; the code here is written from scratch.
