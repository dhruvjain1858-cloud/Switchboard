"""Settings, read from environment variables (or a .env loaded by your shell).

GATEWAY_KEYS            comma-separated API keys that clients must send as `Authorization: Bearer <key>`
GATEWAY_ALLOW_ANONYMOUS set to 1 to run without keys (local experiments only); otherwise the
                        gateway refuses to start, so a missing setting can't leave it open
GATEWAY_PROVIDERS       JSON list, tried in order (first = primary, the rest = fallbacks), e.g.
    [{"name": "groq", "kind": "openai", "base_url": "https://api.groq.com/openai/v1",
      "api_key_env": "GROQ_API_KEY", "model": "llama-3.3-70b-versatile"},
     {"name": "claude", "kind": "anthropic", "api_key_env": "ANTHROPIC_API_KEY",
      "model": "claude-haiku-5-5"}]
REDIS_URL               default redis://localhost:6379/0
TOKENS_PER_MINUTE       per client key, default 20000
CACHE_TTL_SECONDS       default 3600
SEMANTIC_THRESHOLD      cosine similarity needed for a semantic cache hit, default 0.92
EMBEDDINGS              "hash" (offline, near-duplicates only) or a JSON object
                        {"base_url": ..., "api_key_env": ..., "model": ...} for an OpenAI-compatible
                        /embeddings API (OpenAI, or Ollama with nomic-embed-text for free)
PROVIDER_TIMEOUT_S      per attempt, default 20
SWITCHBOARD_DEMO        set to 1 for the public demo: simulated providers, no real API keys
                        (see gateway/demo.py). REDIS_URL, or KV_URL as set by a Vercel
                        Redis integration, still points at a real Redis.
"""

import json
import os
from dataclasses import dataclass, field


@dataclass
class ProviderConfig:
    name: str
    kind: str                    # "openai" (any OpenAI-compatible API) or "anthropic"
    model: str
    base_url: str = ""           # empty = the provider's official URL
    api_key: str = ""
    price_in: float = 0.0        # USD per 1M input tokens, for the cost numbers in /stats
    price_out: float = 0.0


@dataclass
class Settings:
    client_keys: set
    providers: list
    redis_url: str = "redis://localhost:6379/0"
    tokens_per_minute: int = 20_000
    cache_ttl: int = 3600
    semantic_threshold: float = 0.92
    embeddings: dict = field(default_factory=lambda: {"kind": "hash"})
    provider_timeout: float = 20.0
    demo: bool = False


def redis_url():
    return os.environ.get("REDIS_URL") or os.environ.get("KV_URL") or "redis://localhost:6379/0"


def load_settings() -> Settings:
    if os.environ.get("SWITCHBOARD_DEMO") == "1":
        from .demo import demo_settings
        return demo_settings(redis_url())

    providers = []
    for p in json.loads(os.environ.get("GATEWAY_PROVIDERS", "[]")):
        p = dict(p)
        p["api_key"] = os.environ.get(p.pop("api_key_env", ""), p.get("api_key", ""))
        providers.append(ProviderConfig(**p))
    if not providers:
        raise SystemExit("Set GATEWAY_PROVIDERS (see gateway/config.py)")

    emb = os.environ.get("EMBEDDINGS", "hash")
    if emb == "hash":
        embeddings = {"kind": "hash"}
    else:
        embeddings = json.loads(emb)
        embeddings["kind"] = "openai"
        embeddings["api_key"] = os.environ.get(embeddings.pop("api_key_env", ""), "")

    keys = {k.strip() for k in os.environ.get("GATEWAY_KEYS", "").split(",") if k.strip()}
    if not keys and os.environ.get("GATEWAY_ALLOW_ANONYMOUS") != "1":
        raise SystemExit("Set GATEWAY_KEYS (or GATEWAY_ALLOW_ANONYMOUS=1 for local experiments only)")
    return Settings(
        client_keys=keys,
        providers=providers,
        redis_url=redis_url(),
        tokens_per_minute=int(os.environ.get("TOKENS_PER_MINUTE", 20_000)),
        cache_ttl=int(os.environ.get("CACHE_TTL_SECONDS", 3600)),
        semantic_threshold=float(os.environ.get("SEMANTIC_THRESHOLD", 0.92)),
        embeddings=embeddings,
        provider_timeout=float(os.environ.get("PROVIDER_TIMEOUT_S", 20)),
    )
