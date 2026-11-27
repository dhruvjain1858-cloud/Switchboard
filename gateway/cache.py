"""Two-level response cache in Redis.

1. Exact cache: key = hash of (model, messages, temperature, max_tokens).
   Same request -> same answer, instant and free.
2. Semantic cache: for requests that are worded differently but mean the same
   ("What's the capital of France?" vs "capital of france"). We embed the last
   user message and compare it with recent cached questions by cosine similarity.
   A hit needs similarity >= threshold (default 0.92).

Rules that keep cached answers correct:
- Only cache when temperature == 0. With temperature > 0 the caller wants varied
  answers, so returning a stored one would be wrong.
- Semantic entries are grouped by model + everything except the last user
  message (system prompt, earlier turns). The same question in a different
  conversation or with a different system prompt never matches.
- Everything expires after CACHE_TTL_SECONDS, so stale answers age out.

Semantic lookup is a brute-force scan over at most MAX_SEMANTIC_ENTRIES vectors
per group (numpy, ~1 ms for 1,000 entries). Past a few thousand entries the
next step is a vector index (Redis Stack or pgvector with HNSW).
"""

import hashlib
import json

import numpy as np

MAX_SEMANTIC_ENTRIES = 1000


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def cacheable(body: dict) -> bool:
    return float(body.get("temperature", 1.0)) == 0.0 and not body.get("stream")


class ResponseCache:
    def __init__(self, redis, embedder, ttl, threshold):
        self.redis, self.embedder, self.ttl, self.threshold = redis, embedder, ttl, threshold

    @staticmethod
    def _exact_key(body):
        return "cache:exact:" + _digest({k: body.get(k) for k in ("model", "messages", "temperature", "max_tokens")})

    @staticmethod
    def _group(body):
        context = body["messages"][:-1]
        return "cache:sem:" + _digest({"model": body.get("model"), "context": context,
                                       "max_tokens": body.get("max_tokens")})

    @staticmethod
    def _question(body):
        last = body["messages"][-1]
        return str(last.get("content", "")) if last.get("role") == "user" else None

    async def get(self, body):
        """Returns (response, "exact" | "semantic") or (None, None)."""
        hit = await self.redis.get(self._exact_key(body))
        if hit:
            return json.loads(hit), "exact"

        question = self._question(body)
        if question is None:
            return None, None
        group = self._group(body)
        ids = await self.redis.lrange(f"{group}:ids", 0, MAX_SEMANTIC_ENTRIES - 1)
        if not ids:
            return None, None
        vectors = await self.redis.hmget(f"{group}:vec", ids)
        live = [(i, v) for i, v in zip(ids, vectors) if v is not None]
        if not live:
            return None, None

        query = await self.embedder.embed(question)
        matrix = np.frombuffer(b"".join(v for _, v in live), dtype=np.float32).reshape(len(live), -1)
        scores = matrix @ query                       # vectors are unit length, so dot = cosine
        best = int(np.argmax(scores))
        if scores[best] < self.threshold:
            return None, None
        answer = await self.redis.get(f"{group}:ans:{live[best][0].decode()}")
        if answer is None:                            # expired between the two reads
            return None, None
        return json.loads(answer), "semantic"

    async def put(self, body, response):
        data = json.dumps(response)
        await self.redis.set(self._exact_key(body), data, ex=self.ttl)

        question = self._question(body)
        if question is None:
            return
        group = self._group(body)
        entry_id = _digest(question)[:16]
        vector = (await self.embedder.embed(question)).astype(np.float32).tobytes()
        pipe = self.redis.pipeline()
        pipe.set(f"{group}:ans:{entry_id}", data, ex=self.ttl)
        pipe.hset(f"{group}:vec", entry_id, vector)
        pipe.lrem(f"{group}:ids", 0, entry_id)
        pipe.lpush(f"{group}:ids", entry_id)          # newest first
        pipe.ltrim(f"{group}:ids", 0, MAX_SEMANTIC_ENTRIES - 1)
        pipe.expire(f"{group}:ids", self.ttl)
        pipe.expire(f"{group}:vec", self.ttl)
        await pipe.execute()
