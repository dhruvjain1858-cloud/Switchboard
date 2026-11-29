"""Gateway tests. No API keys or servers: fakeredis stands in for Redis and an
httpx MockTransport stands in for the LLM providers."""

import json

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from gateway.app import create_app
from gateway.config import ProviderConfig, Settings
from gateway.router import FAILURES_TO_OPEN


class FakeProviders:
    """Each provider (matched by URL host) answers from its own script:
    'ok', an HTTP status code like 500, or 'timeout'. The last item repeats."""

    def __init__(self, **scripts):
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.calls = {k: 0 for k in scripts}

    def __call__(self, request):
        host = request.url.host.split(".")[0]
        self.calls[host] += 1
        script = self.scripts[host]
        action = script.pop(0) if len(script) > 1 else script[0]
        if action == "timeout":
            raise httpx.ReadTimeout("upstream timed out", request=request)
        if action == "badjson":
            return httpx.Response(200, text="<html>502 Bad Gateway</html>")
        if action != "ok":
            return httpx.Response(action, json={"error": "upstream error"})
        body = json.loads(request.content)
        if "anthropic" in host:
            return httpx.Response(200, json={"id": "msg_1", "content": [{"type": "text", "text": f"claude says hi"}],
                                             "stop_reason": "end_turn", "usage": {"input_tokens": 10, "output_tokens": 5}})
        return httpx.Response(200, json={
            "id": "c1", "object": "chat.completion", "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": f"{host} says hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}})


def make_client(fake, tokens_per_minute=100_000, providers=None):
    providers = providers or [
        ProviderConfig(name="primary", kind="openai", model="m1", base_url="https://primary.test/v1", price_in=1, price_out=2),
        ProviderConfig(name="backup", kind="openai", model="m2", base_url="https://backup.test/v1"),
    ]
    settings = Settings(client_keys={"k1", "k2"}, providers=providers, tokens_per_minute=tokens_per_minute)
    app = create_app(settings, redis=fakeredis.FakeAsyncRedis(),
                     http=httpx.AsyncClient(transport=httpx.MockTransport(fake)))
    return TestClient(app)


AUTH = {"authorization": "Bearer k1"}


def ask(client, text="What is the capital of France?", key="k1", **extra):
    body = {"model": "auto", "temperature": 0, "max_tokens": 50,
            "messages": [{"role": "user", "content": text}], **extra}
    return client.post("/v1/chat/completions", json=body, headers={"authorization": f"Bearer {key}"})


def test_routes_to_primary_and_reports_headers():
    fake = FakeProviders(primary=["ok"], backup=["ok"])
    with make_client(fake) as c:
        r = ask(c)
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == "primary says hi"
    assert r.headers["x-gateway-provider"] == "primary" and r.headers["x-gateway-cache"] == "miss"


def test_rejects_unknown_key():
    with make_client(FakeProviders(primary=["ok"], backup=["ok"])) as c:
        assert ask(c, key="nope").status_code == 401


@pytest.mark.parametrize("failure", [500, 429, "timeout"])
def test_falls_back_on_retryable_failure(failure):
    fake = FakeProviders(primary=[failure], backup=["ok"])
    with make_client(fake) as c:
        r = ask(c)
        stats = c.get("/stats", headers=AUTH).json()
    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "backup"
    assert stats["fallbacks"] == 1 and stats["provider_failures:primary"] == 1


def test_does_not_retry_bad_request():
    fake = FakeProviders(primary=[400], backup=["ok"])
    with make_client(fake) as c:
        r = ask(c)
    assert r.status_code == 400 and fake.calls["backup"] == 0   # a bad request is bad everywhere


def test_503_when_every_provider_fails():
    fake = FakeProviders(primary=[500], backup=["timeout"])
    with make_client(fake) as c:
        r = ask(c)
    assert r.status_code == 503 and len(r.json()["attempts"]) == 2


def test_circuit_breaker_skips_a_dead_provider():
    fake = FakeProviders(primary=[500], backup=["ok"])
    with make_client(fake) as c:
        for i in range(FAILURES_TO_OPEN + 3):
            assert ask(c, text=f"question {i}").status_code == 200
    assert fake.calls["primary"] == FAILURES_TO_OPEN          # after 3 failures it stops being called


def test_exact_cache_hit_skips_the_provider():
    fake = FakeProviders(primary=["ok"], backup=["ok"])
    with make_client(fake) as c:
        ask(c)
        r = ask(c)
        stats = c.get("/stats", headers=AUTH).json()
    assert r.headers["x-gateway-cache"] == "exact" and fake.calls["primary"] == 1
    assert stats["tokens_saved"] == 15 and stats["cache_hit_rate"] == 0.5


def test_semantic_cache_hit_on_near_duplicate():
    fake = FakeProviders(primary=["ok"], backup=["ok"])
    with make_client(fake) as c:
        ask(c, text="What is the capital of France?")
        r = ask(c, text="what is the capital of france")
    assert r.headers["x-gateway-cache"] == "semantic" and fake.calls["primary"] == 1


def test_different_question_is_not_a_cache_hit():
    fake = FakeProviders(primary=["ok"], backup=["ok"])
    with make_client(fake) as c:
        ask(c, text="What is the capital of France?")
        r = ask(c, text="How do I reverse a linked list in Python?")
    assert r.headers["x-gateway-cache"] == "miss" and fake.calls["primary"] == 2


def test_same_question_with_different_system_prompt_is_not_shared():
    fake = FakeProviders(primary=["ok"], backup=["ok"])
    with make_client(fake) as c:
        ask(c)
        body = {"model": "auto", "temperature": 0, "max_tokens": 50, "messages": [
            {"role": "system", "content": "Answer in Hindi."},
            {"role": "user", "content": "What is the capital of France?"}]}
        r = c.post("/v1/chat/completions", json=body, headers={"authorization": "Bearer k1"})
    assert r.headers["x-gateway-cache"] == "miss"


def test_temperature_above_zero_is_never_cached():
    fake = FakeProviders(primary=["ok"], backup=["ok"])
    with make_client(fake) as c:
        ask(c, temperature=0.7)
        r = ask(c, temperature=0.7)
    assert r.headers["x-gateway-cache"] == "skip" and fake.calls["primary"] == 2


def test_rate_limit_is_per_key_and_returns_retry_after():
    fake = FakeProviders(primary=["ok"], backup=["ok"])
    # each request reserves ~8 prompt tokens + 50 max_tokens; settles to 15 actual
    with make_client(fake, tokens_per_minute=100) as c:
        codes = [ask(c, text=f"q{i}", key="k1").status_code for i in range(10)]
        other = ask(c, text="q-other", key="k2")
    assert 429 in codes
    assert other.status_code == 200                           # k2 has its own budget


def test_settling_refunds_unused_reservation():
    fake = FakeProviders(primary=["ok"], backup=["ok"])
    # Without settling, each request would hold its full ~58-token reservation and the
    # third would be refused. Settling brings each down to the real 15 tokens.
    with make_client(fake, tokens_per_minute=120) as c:
        codes = [ask(c, text=f"question {i}").status_code for i in range(4)]
    assert codes == [200, 200, 200, 200]


def test_anthropic_provider_is_translated_to_openai_format():
    fake = FakeProviders(anthropic=["ok"])
    providers = [ProviderConfig(name="claude", kind="anthropic", model="claude-x", base_url="https://anthropic.test")]
    with make_client(fake, providers=providers) as c:
        r = ask(c, messages=[{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}])
    data = r.json()
    assert data["choices"][0]["message"]["content"] == "claude says hi"
    assert data["usage"]["total_tokens"] == 15


def test_streaming_is_rejected_clearly():
    with make_client(FakeProviders(primary=["ok"], backup=["ok"])) as c:
        assert ask(c, stream=True).status_code == 400


def test_broken_response_body_falls_back():
    fake = FakeProviders(primary=["badjson"], backup=["ok"])
    with make_client(fake) as c:
        r = ask(c)
    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "backup"


def test_cache_failure_never_breaks_a_request():
    fake = FakeProviders(primary=["ok"], backup=["ok"])
    with make_client(fake) as c:
        ask(c, text="What is the capital of France?")          # fills the semantic cache normally

        async def broken(text):
            raise httpx.ConnectError("embeddings service down")
        c.app.state.cache.embedder.embed = broken
        # Lookup fails (the semantic cache has entries, so it must embed the question): skip the cache.
        r1 = ask(c, text="How do I reverse a linked list?")
        # Storing fails too (empty group, so lookup never embeds; the store step does).
        r2 = ask(c, text="Any question", messages=[{"role": "system", "content": "new context"},
                                                  {"role": "user", "content": "Any question"}])
        stats = c.get("/stats", headers=AUTH).json()
    assert r1.status_code == 200 and r1.headers["x-gateway-cache"] == "skip"
    assert r2.status_code == 200
    assert stats["cache_errors"] >= 2 and stats["cache_miss"] == 2   # the first request and r2; not r1


def test_refuses_to_start_without_client_keys(monkeypatch):
    from gateway.config import load_settings
    monkeypatch.setenv("GATEWAY_PROVIDERS", '[{"name": "p", "kind": "openai", "model": "m"}]')
    monkeypatch.delenv("GATEWAY_KEYS", raising=False)
    monkeypatch.delenv("GATEWAY_ALLOW_ANONYMOUS", raising=False)
    with pytest.raises(SystemExit):
        load_settings()
    monkeypatch.setenv("GATEWAY_ALLOW_ANONYMOUS", "1")
    assert load_settings().client_keys == set()


def test_malformed_body_is_a_400_not_a_crash():
    with make_client(FakeProviders(primary=["ok"], backup=["ok"])) as c:
        bad = c.post("/v1/chat/completions", content="{not json", headers={**AUTH, "content-type": "application/json"})
        not_object = c.post("/v1/chat/completions", json=["hi"], headers=AUTH)
    assert bad.status_code == 400 and "valid JSON" in bad.json()["detail"]
    assert not_object.status_code == 400 and "JSON object" in not_object.json()["detail"]


def test_stats_need_a_gateway_key():
    with make_client(FakeProviders(primary=["ok"], backup=["ok"])) as c:
        assert c.get("/stats").status_code == 401
        assert c.get("/stats", headers=AUTH).status_code == 200
