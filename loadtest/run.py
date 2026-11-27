"""Load test: two fake providers + the real gateway + real Redis.

    python loadtest/run.py            # needs redis-server running on localhost:6379

Setup
  primary provider: ~300 ms per call, 15% of calls fail with 503
  backup provider:  ~500 ms per call, never fails
  600 requests, 20 at a time, drawn from 150 distinct questions, so many are
  repeats or near-duplicates (different case/punctuation), like a real FAQ bot.

It runs the same traffic twice: once with temperature 0 (cache on) and once with
temperature 0.7 (cache off), and compares them.
"""

import asyncio
import os
import random
import signal
import statistics
import subprocess
import sys
import time

import httpx
import redis


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from loadtest.mock_upstream import normalise  # noqa: E402
TOPICS = ["refund policy", "shipping time to Delhi", "order tracking", "cash on delivery", "return window",
          "warranty on lamps", "bulk order discount", "GST invoice", "changing my address", "cancel an order"]
TEMPLATES = ["What is your {}?", "Tell me about the {}.", "How does the {} work?",
             "I have a question about the {}.", "Can you explain the {}?",
             "Is there any {}?", "Where can I find the {}?", "Quick question on the {}.",
             "Help me understand the {}.", "Need info on the {}.", "Please explain the {} to me.",
             "Any details about the {}?", "What should I know about the {}?", "Explain the {} briefly.",
             "Give me a summary of the {}."]
DISTINCT = [t.format(topic) for topic in TOPICS for t in TEMPLATES]        # 150 questions


def variant(q, rng):
    """Same question, typed differently."""
    return rng.choice([q, q.lower(), q.rstrip("?.") , q.upper(), "  " + q + "  ", q.replace("?", " ?")])


def start(cmd, env):
    return subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


async def wait_up(url):
    async with httpx.AsyncClient() as c:
        for _ in range(100):
            try:
                await c.get(url)
                return
            except httpx.TransportError:
                await asyncio.sleep(0.1)
    raise RuntimeError(f"{url} did not start")


async def fire(n, concurrency, temperature, seed=7):
    rng = random.Random(seed)
    # Zipf-like popularity: a few questions are asked a lot, most rarely.
    weights = [1 / (i + 1) for i in range(len(DISTINCT))]
    prompts = [variant(rng.choices(DISTINCT, weights)[0], rng) for _ in range(n)]
    sem = asyncio.Semaphore(concurrency)
    results = []

    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", timeout=30) as c:
        async def one(p):
            async with sem:
                t0 = time.perf_counter()
                r = await c.post("/v1/chat/completions", headers={"authorization": "Bearer load"}, json={
                    "model": "auto", "temperature": temperature, "max_tokens": 150,
                    "messages": [{"role": "user", "content": p}]})
                answer = r.json()["choices"][0]["message"]["content"] if r.status_code == 200 else None
                results.append((r.status_code, r.headers.get("x-gateway-cache"),
                                r.headers.get("x-gateway-provider"), (time.perf_counter() - t0) * 1000,
                                answer == normalise(p)))
        t0 = time.perf_counter()
        await asyncio.gather(*(one(p) for p in prompts))
        wall = time.perf_counter() - t0
        stats = (await c.get("/stats")).json()
    return results, wall, stats


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))] if xs else 0


def report(label, results, wall, stats):
    ok = [r for r in results if r[0] == 200]
    lat = [r[3] for r in ok]
    hits = [r[3] for r in ok if r[1] in ("exact", "semantic")]
    upstream = sum(v for k, v in stats.items() if k.startswith("provider_calls:"))
    print(f"\n== {label} ==")
    print(f"  success rate        {len(ok)}/{len(results)}")
    print(f"  throughput          {len(results) / wall:.0f} req/s")
    print(f"  latency p50 / p95   {statistics.median(lat):.0f} / {pct(lat, 0.95):.0f} ms")
    if hits:
        print(f"  cache-hit latency   p50 {statistics.median(hits):.1f} ms")
    print(f"  cache hits          exact {stats.get('cache_exact', 0):.0f}, semantic {stats.get('cache_semantic', 0):.0f} "
          f"(hit rate {stats.get('cache_hit_rate', 0):.0%})")
    wrong = sum(1 for r in ok if not r[4])
    print(f"  wrong answers       {wrong}  (cached answer belonged to a different question)")
    print(f"  upstream LLM calls  {upstream:.0f}  (fallbacks used: {stats.get('fallbacks', 0):.0f})")
    print(f"  tokens used/saved   {stats.get('tokens_used', 0):.0f} / {stats.get('tokens_saved', 0):.0f}")
    return upstream, stats.get("tokens_used", 0)


async def main():
    procs = [
        start([sys.executable, "-m", "uvicorn", "loadtest.mock_upstream:app", "--port", "9001", "--log-level", "warning"],
              {"NAME": "primary", "LATENCY_MS": "300", "FAIL_RATE": "0.15"}),
        start([sys.executable, "-m", "uvicorn", "loadtest.mock_upstream:app", "--port", "9002", "--log-level", "warning"],
              {"NAME": "backup", "LATENCY_MS": "500", "FAIL_RATE": "0"}),
    ]
    gateway_env = {
        "GATEWAY_KEYS": "load", "TOKENS_PER_MINUTE": "10000000", "EMBEDDINGS": "hash",
        "GATEWAY_PROVIDERS": '[{"name":"primary","kind":"openai","model":"m","base_url":"http://127.0.0.1:9001/v1"},'
                             '{"name":"backup","kind":"openai","model":"m","base_url":"http://127.0.0.1:9002/v1"}]',
    }
    try:
        await wait_up("http://127.0.0.1:9001/docs")
        await wait_up("http://127.0.0.1:9002/docs")
        runs = {}
        for label, temp in (("cache OFF (temperature 0.7)", 0.7), ("cache ON (temperature 0)", 0.0)):
            redis.Redis().flushdb()
            gw = start([sys.executable, "-m", "uvicorn", "gateway.app:app", "--port", "8000", "--log-level", "warning"],
                       gateway_env)
            try:
                await wait_up("http://127.0.0.1:8000/healthz")
                runs[label] = report(label, *(await fire(600, 20, temp)))
            finally:
                gw.send_signal(signal.SIGINT)
                gw.wait(10)
        (off_calls, off_tokens), (on_calls, on_tokens) = runs.values()
        print(f"\nCache cut upstream LLM calls by {1 - on_calls / off_calls:.0%} "
              f"and tokens billed by {1 - on_tokens / off_tokens:.0%} on this traffic.")
    finally:
        for p in procs:
            p.send_signal(signal.SIGINT)
            p.wait(10)


if __name__ == "__main__":
    asyncio.run(main())
