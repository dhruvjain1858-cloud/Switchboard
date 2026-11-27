"""Text -> unit-length vector, for the semantic cache.

ApiEmbedder: any OpenAI-compatible /embeddings endpoint. OpenAI's
  text-embedding-3-small, or Ollama's nomic-embed-text locally for free.
  This is what catches real paraphrases.
HashEmbedder: no model and no network. Hashes word and character trigrams into a
  fixed-size vector. Only catches near-duplicates (case, punctuation, word order,
  small typos), not real paraphrases. Used by the tests and the offline load test.
"""

import hashlib
import re

import httpx
import numpy as np


def _unit(v):
    n = np.linalg.norm(v)
    return (v / n).astype(np.float32) if n else v.astype(np.float32)


class HashEmbedder:
    def __init__(self, dims=512):
        self.dims = dims

    async def embed(self, text):
        v = np.zeros(self.dims, dtype=np.float32)
        words = re.findall(r"[a-z0-9]+", text.lower())
        joined = " ".join(words)
        features = words + [joined[i:i + 3] for i in range(max(len(joined) - 2, 0))]
        for f in features:
            h = int.from_bytes(hashlib.md5(f.encode()).digest()[:4], "little")
            v[h % self.dims] += 1.0
        return _unit(v)


class ApiEmbedder:
    def __init__(self, http: httpx.AsyncClient, base_url, model, api_key=""):
        self.http, self.base_url, self.model, self.api_key = http, base_url.rstrip("/"), model, api_key

    async def embed(self, text):
        headers = {"authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        resp = await self.http.post(f"{self.base_url}/embeddings", headers=headers, timeout=10,
                                    json={"model": self.model, "input": text})
        resp.raise_for_status()
        return _unit(np.array(resp.json()["data"][0]["embedding"], dtype=np.float32))
