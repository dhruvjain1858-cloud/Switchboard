"""Upstream LLM providers.

The gateway speaks the OpenAI chat format to clients. Each provider turns that
into its own API call and returns a reply in the same OpenAI format, so the
rest of the gateway never cares which provider answered.
"""

import time

import httpx

from .config import ProviderConfig


class ProviderError(Exception):
    """retryable=True means another provider might succeed (timeout, 429, 5xx).
    retryable=False means the request itself is bad (400), so trying again is pointless."""

    def __init__(self, message, retryable):
        super().__init__(message)
        self.retryable = retryable


def _raise_for(resp: httpx.Response, name: str):
    if resp.status_code < 400:
        return
    retryable = resp.status_code == 429 or resp.status_code >= 500
    raise ProviderError(f"{name} returned {resp.status_code}: {resp.text[:200]}", retryable)


def _json(resp: httpx.Response, name: str) -> dict:
    """A broken body from a provider is that provider's fault, so another provider may succeed."""
    try:
        return resp.json()
    except ValueError:
        raise ProviderError(f"{name} returned a response that is not valid JSON", retryable=True) from None


class OpenAICompatible:
    def __init__(self, cfg: ProviderConfig, http: httpx.AsyncClient):
        self.cfg, self.http = cfg, http

    async def chat(self, body: dict, timeout: float) -> dict:
        payload = {**body, "model": self.cfg.model}
        headers = {"authorization": f"Bearer {self.cfg.api_key}"} if self.cfg.api_key else {}
        base = (self.cfg.base_url or "https://api.openai.com/v1").rstrip("/")
        resp = await self.http.post(f"{base}/chat/completions",
                                    json=payload, headers=headers, timeout=timeout)
        _raise_for(resp, self.cfg.name)
        data = _json(resp, self.cfg.name)
        if not data.get("choices"):
            raise ProviderError(f"{self.cfg.name} returned no choices", retryable=True)
        return data


class Anthropic:
    """Translates OpenAI-format messages to Claude's Messages API and back."""

    def __init__(self, cfg: ProviderConfig, http: httpx.AsyncClient):
        self.cfg, self.http = cfg, http

    async def chat(self, body: dict, timeout: float) -> dict:
        system = "\n".join(m["content"] for m in body["messages"] if m["role"] == "system")
        messages = [m for m in body["messages"] if m["role"] != "system"]
        payload = {"model": self.cfg.model, "messages": messages,
                   "max_tokens": body.get("max_tokens") or 1024}
        if system:
            payload["system"] = system
        if "temperature" in body:
            payload["temperature"] = body["temperature"]
        base = (self.cfg.base_url or "https://api.anthropic.com").rstrip("/")
        resp = await self.http.post(
            f"{base}/v1/messages",
            json=payload, timeout=timeout,
            headers={"x-api-key": self.cfg.api_key, "anthropic-version": "2023-06-01"})
        _raise_for(resp, self.cfg.name)
        data = _json(resp, self.cfg.name)
        text = "".join(b.get("text", "") for b in data.get("content", []))
        usage = data.get("usage", {})
        return {
            "id": data.get("id", ""), "object": "chat.completion", "created": int(time.time()),
            "model": self.cfg.model,
            "choices": [{"index": 0, "finish_reason": data.get("stop_reason", "stop"),
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": usage.get("input_tokens", 0),
                      "completion_tokens": usage.get("output_tokens", 0),
                      "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0)},
        }


def make_provider(cfg: ProviderConfig, http: httpx.AsyncClient):
    return Anthropic(cfg, http) if cfg.kind == "anthropic" else OpenAICompatible(cfg, http)
