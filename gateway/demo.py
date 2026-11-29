"""Public demo mode: simulated providers, so the live site never calls or pays for a real LLM.

Turn it on with SWITCHBOARD_DEMO=1. Everything else in the request path is the real gateway:
the same auth, Lua rate limiter, exact and semantic cache, fallback router and Redis-backed
circuit breaker. Only the last hop (the provider) is simulated.

Visitors can put a provider into a fault for 60 seconds:
  slow       every call takes longer than the gateway's timeout
  down       every call returns 503
  throttled  every call returns 429
Faults clear themselves, so one visitor can't leave the demo broken for the next.
"""

import asyncio
import math
import random
import re
import time

import httpx

from .config import ProviderConfig, Settings
from .providers import ProviderError

FAULT_SECONDS = 60
FAULTS = ("slow", "down", "throttled")
DEMO_TIMEOUT_S = 1.5
DAILY_REQUEST_CAP = 800          # keeps the free Redis plan's monthly command budget safe
DEMO_KEYS = {"demo-web": "web app", "demo-batch": "batch job"}

# Prices are illustrative (USD per 1M tokens), only so /stats can show a cost.
PROVIDERS = [
    ProviderConfig(name="groq", kind="simulated", model="llama-3.3-70b (simulated)", price_in=0.59, price_out=0.79),
    ProviderConfig(name="openai", kind="simulated", model="gpt-4o-mini (simulated)", price_in=0.15, price_out=0.60),
    ProviderConfig(name="claude", kind="simulated", model="claude-haiku (simulated)", price_in=1.00, price_out=5.00),
]
LATENCY_MS = {"groq": (140, 320), "openai": (320, 650), "claude": (420, 800)}

# The demo plays a support assistant for an online furniture store.
FAQ = [
    ("What is your return policy?", "You can return any item within 30 days of delivery. Pickup is free; the refund reaches your original payment method within 5 to 7 working days."),
    ("How long does delivery take to Bengaluru?", "Small items reach Bengaluru in 3 to 5 days. Furniture that needs assembly takes 7 to 10 days, and we call before the delivery slot."),
    ("Do you offer cash on delivery?", "Yes, for orders up to Rs 50,000. Above that, please pay online or by bank transfer."),
    ("How do I track my order?", "Open My Orders and choose Track. You'll also get an SMS with the courier link when the order leaves the warehouse."),
    ("Can I change my delivery address?", "Yes, until the order is packed. Go to My Orders, choose the order, then Change address."),
    ("Is assembly included with the bed?", "Yes. Beds, wardrobes and dining tables include free assembly by our team on the delivery day."),
    ("What warranty do your sofas have?", "Sofas have a 3-year warranty on the frame and 1 year on the fabric and foam."),
    ("Can I cancel my order?", "You can cancel free of charge before the order ships. After that, you can refuse delivery or return it within 30 days."),
    ("Do you give a GST invoice?", "Yes. Add your GSTIN at checkout and the invoice is emailed when the order ships."),
    ("Is there a discount on bulk orders?", "Orders of 10 or more pieces get 8 percent off. Write to bulk@example-store.in for a quote."),
    ("What wood is the dining table made of?", "The Aranya dining table is solid sheesham wood with a matte lacquer finish."),
    ("How do I clean a fabric sofa?", "Vacuum weekly and blot spills at once with a damp cloth. For stains, use mild soap; never soak the fabric."),
]

STOPWORDS = set("a an the i my me we our you your is are do does can how what when where which who with to on of for "
                "in it and or any there this that be will".split())


def _words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOPWORDS


def answer_for(question):
    q = _words(question)
    best, score = None, 0.0
    for faq_q, faq_a in FAQ:
        f = _words(faq_q)
        s = len(q & f) / (len(q | f) or 1)
        if s > score:
            best, score = faq_a, s
    if score >= 0.3:
        return best
    return "I can help with orders, delivery, returns, warranties and our furniture. Could you tell me a little more?"


def fault_key(name):
    return f"sim:fault:{name}"


class SimulatedProvider:
    """Behaves like an OpenAI-compatible API: realistic latency, real error codes, token usage."""

    def __init__(self, cfg: ProviderConfig, redis, rng=None):
        self.cfg, self.redis = cfg, redis
        self.rng = rng or random.Random()

    async def chat(self, body, timeout):
        fault = await self.redis.get(fault_key(self.cfg.name))
        fault = fault.decode() if fault else None
        if fault == "slow":
            await asyncio.sleep(timeout)
            raise httpx.ReadTimeout(f"{self.cfg.name} did not answer within {timeout} s")
        lo, hi = LATENCY_MS[self.cfg.name]
        await asyncio.sleep(self.rng.uniform(lo, hi) / 1000)
        if fault == "down":
            raise ProviderError(f"{self.cfg.name} returned 503: service unavailable (simulated outage)", retryable=True)
        if fault == "throttled":
            raise ProviderError(f"{self.cfg.name} returned 429: rate limit reached (simulated)", retryable=True)

        question = str(body["messages"][-1].get("content", ""))
        text = answer_for(question)
        prompt = math.ceil(sum(len(str(m.get("content", ""))) for m in body["messages"]) / 4) + 4
        completion = math.ceil(len(text) / 4)
        return {
            "id": f"sim-{self.rng.getrandbits(32):08x}", "object": "chat.completion", "created": int(time.time()),
            "model": self.cfg.model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion},
        }


def demo_settings(redis_url):
    return Settings(client_keys=set(DEMO_KEYS), providers=list(PROVIDERS), redis_url=redis_url,
                    tokens_per_minute=6000, cache_ttl=6 * 3600, semantic_threshold=0.92,
                    embeddings={"kind": "hash"}, provider_timeout=DEMO_TIMEOUT_S, demo=True)
