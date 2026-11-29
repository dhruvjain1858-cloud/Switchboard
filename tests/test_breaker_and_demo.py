"""Circuit breaker in Redis (shared, half-open probe) and the public demo mode."""

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from gateway import demo
from gateway.app import create_app
from gateway.config import load_settings
from gateway.router import FAILURES_TO_OPEN, OPEN_SECONDS
from test_gateway import AUTH, FakeProviders, ask, make_client


class Clock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


def with_clock(c):
    clock = Clock()
    c.app.state.router.breakers.clock = clock
    return clock


def trip_primary(c):
    for i in range(FAILURES_TO_OPEN):
        assert ask(c, text=f"trip {i}").headers["x-gateway-provider"] == "backup"


def test_half_open_probe_closes_the_circuit_when_the_provider_recovers():
    fake = FakeProviders(primary=[500, 500, 500, "ok"], backup=["ok"])
    with make_client(fake) as c:
        clock = with_clock(c)
        trip_primary(c)
        assert ask(c, text="while open").headers["x-gateway-provider"] == "backup"
        assert fake.calls["primary"] == FAILURES_TO_OPEN
        clock.now += OPEN_SECONDS + 1
        assert ask(c, text="probe").headers["x-gateway-provider"] == "primary"   # the probe succeeds
        assert ask(c, text="after").headers["x-gateway-provider"] == "primary"
        assert c.get("/providers", headers=AUTH).json()[0]["state"] == "closed"


def test_failed_probe_opens_the_circuit_again():
    fake = FakeProviders(primary=[500], backup=["ok"])
    with make_client(fake) as c:
        clock = with_clock(c)
        trip_primary(c)
        clock.now += OPEN_SECONDS + 1
        assert c.get("/providers", headers=AUTH).json()[0]["state"] == "half-open"
        ask(c, text="probe")                                  # probe fails, backup answers
        assert fake.calls["primary"] == FAILURES_TO_OPEN + 1
        ask(c, text="next")
        assert fake.calls["primary"] == FAILURES_TO_OPEN + 1  # skipped again
        p = c.get("/providers", headers=AUTH).json()[0]
        assert p["state"] == "open" and 29 <= p["retry_in_s"] <= 30


def test_only_one_request_gets_the_half_open_probe():
    fake = FakeProviders(primary=[500], backup=["ok"])
    with make_client(fake) as c:
        clock = with_clock(c)
        trip_primary(c)
        clock.now += OPEN_SECONDS + 1
        breakers = c.app.state.router.breakers
        first = c.portal.call(breakers.acquire, "primary", 2000)
        second = c.portal.call(breakers.acquire, "primary", 2000)
    assert (first, second) == (2, 0)     # 2 = you are the probe, 0 = skip


def test_breaker_state_is_shared_between_gateway_instances():
    server = fakeredis.FakeServer()
    fake = FakeProviders(primary=[500], backup=["ok"])
    from gateway.config import ProviderConfig, Settings
    cfgs = [ProviderConfig(name="primary", kind="openai", model="m1", base_url="https://primary.test/v1"),
            ProviderConfig(name="backup", kind="openai", model="m2", base_url="https://backup.test/v1")]

    def instance():
        s = Settings(client_keys={"k1"}, providers=cfgs)
        return TestClient(create_app(s, redis=fakeredis.FakeAsyncRedis(server=server),
                                     http=httpx.AsyncClient(transport=httpx.MockTransport(fake))))
    with instance() as one, instance() as two:
        trip_primary(one)
        before = fake.calls["primary"]
        assert ask(two, text="on the other instance").headers["x-gateway-provider"] == "backup"
    assert fake.calls["primary"] == before                    # instance two skipped it too


def test_bad_requests_do_not_open_the_circuit():
    fake = FakeProviders(primary=[400, 400, 400, "ok"], backup=["ok"])
    with make_client(fake) as c:
        for i in range(FAILURES_TO_OPEN):
            assert ask(c, text=f"bad {i}").status_code == 400
        assert ask(c, text="good").headers["x-gateway-provider"] == "primary"


# ---------- demo mode ----------

@pytest.fixture
def demo_client(monkeypatch):
    monkeypatch.setattr(demo, "LATENCY_MS", {n: (0, 1) for n in demo.LATENCY_MS})
    settings = demo.demo_settings("redis://unused")
    settings.provider_timeout = 0.05
    with TestClient(create_app(settings, redis=fakeredis.FakeAsyncRedis())) as c:
        yield c


def demo_ask(c, text="What is your return policy?", key="demo-web", **extra):
    return ask(c, text=text, key=key, **extra)


def test_demo_answers_from_simulated_providers(demo_client):
    r = demo_ask(demo_client)
    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "groq"
    assert "30 days" in r.json()["choices"][0]["message"]["content"]
    assert demo_ask(demo_client, text="what is your return policy").headers["x-gateway-cache"] == "semantic"


@pytest.mark.parametrize("mode", demo.FAULTS)
def test_demo_fault_makes_the_gateway_fall_back(demo_client, mode):
    assert demo_client.post("/demo/faults", json={"provider": "groq", "mode": mode}).status_code == 200
    r = demo_ask(demo_client, text="Do you offer cash on delivery?")
    assert r.status_code == 200 and r.headers["x-gateway-provider"] == "openai"
    entry = demo_client.get("/demo/state").json()["log"][0]
    assert entry["provider"] == "openai" and "error" in entry["attempts"][0]
    groq = demo_client.get("/demo/state").json()["providers"][0]
    assert groq["fault"] == mode and 0 < groq["fault_clears_in_s"] <= demo.FAULT_SECONDS


def test_demo_all_providers_down_gives_503_and_is_logged(demo_client):
    for name in ("groq", "openai", "claude"):
        demo_client.post("/demo/faults", json={"provider": name, "mode": "down"})
    r = demo_ask(demo_client, text="How do I track my order?")
    assert r.status_code == 503
    assert demo_client.get("/demo/state").json()["log"][0]["status"] == 503


def test_demo_rejects_unknown_fault_and_provider(demo_client):
    assert demo_client.post("/demo/faults", json={"provider": "groq", "mode": "explode"}).status_code == 400
    assert demo_client.post("/demo/faults", json={"provider": "nope", "mode": "down"}).status_code == 400


def test_demo_daily_cap(demo_client, monkeypatch):
    monkeypatch.setattr(demo, "DAILY_REQUEST_CAP", 2)
    codes = [demo_ask(demo_client, text=f"question {i}").status_code for i in range(3)]
    assert codes == [200, 200, 429]


def test_demo_reset_clears_state_and_is_rate_limited(demo_client):
    demo_ask(demo_client)
    demo_client.post("/demo/faults", json={"provider": "groq", "mode": "down"})
    assert demo_client.get("/demo/reset").status_code == 200
    state = demo_client.get("/demo/state").json()
    assert state["log"] == [] and state["stats"].get("requests", 0) == 0 and state["providers"][0]["fault"] is None
    assert demo_ask(demo_client).headers["x-gateway-cache"] == "miss"     # cache cleared too
    assert demo_client.get("/demo/reset").status_code == 429


def test_demo_endpoints_are_off_outside_demo_mode():
    with make_client(FakeProviders(primary=["ok"], backup=["ok"])) as c:
        assert c.get("/demo/state").status_code == 404
        assert c.post("/demo/faults", json={"provider": "primary", "mode": "down"}).status_code == 404


def test_prompts_are_only_logged_in_demo_mode():
    with make_client(FakeProviders(primary=["ok"], backup=["ok"])) as c:
        ask(c)
        assert c.portal.call(c.app.state.redis.exists, "log") == 0


def test_demo_settings_from_environment(monkeypatch):
    monkeypatch.setenv("SWITCHBOARD_DEMO", "1")
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.setenv("KV_URL", "rediss://example:6379")
    s = load_settings()
    assert s.demo and s.redis_url == "rediss://example:6379"
    assert {p.kind for p in s.providers} == {"simulated"} and s.client_keys == set(demo.DEMO_KEYS)


def test_redis_down_gives_a_clear_503():
    from gateway.config import ProviderConfig, Settings
    s = Settings(client_keys={"k1"}, providers=[ProviderConfig(name="p", kind="openai", model="m")],
                 redis_url="redis://127.0.0.1:1/0")
    with TestClient(create_app(s)) as c:
        r = c.get("/stats", headers={"authorization": "Bearer k1"})
    assert r.status_code == 503 and "Redis" in r.json()["error"]


def test_simulated_answers_match_on_meaning_words_not_filler():
    assert all(demo.answer_for(q) == a for q, a in demo.FAQ)
    assert demo.answer_for("Do you deliver to Mysuru on weekends?") != demo.answer_for("Do you offer cash on delivery?")


def test_provider_status_needs_a_gateway_key():
    with make_client(FakeProviders(primary=["ok"], backup=["ok"])) as c:
        assert c.get("/providers").status_code == 401
        assert c.get("/providers", headers=AUTH).status_code == 200
