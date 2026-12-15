"""End-to-end tests of the HTTP API against the in-process fake LLM."""
import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from planner.config import ROOT
from planner.runtime import build_runtime
from planner.server import create_app
from planner.testing.fake_llm import FakeLLM


def make_app(fake: FakeLLM, **kw):
    return create_app(lambda: build_runtime(transport=fake.transport(), **kw))


def test_plan_happy_path():
    fake = FakeLLM(latency_ms=1)
    with TestClient(make_app(fake)) as client:
        r = client.post("/v1/plan", json={"scenario": "A broker wants to offer API trading to retail clients.", "max_cost_usd": 0.05})
        assert r.status_code == 200, r.text
        body = r.json()
        assert set(body) >= {"plan", "not_allowed", "open_questions", "usage"}
        assert body["plan"], "fake drafter quotes real text, so citations must survive verification"
        for step in body["plan"]:
            for c in step["citations"]:
                assert c["document"].endswith((".pdf", ".docx")) and c["page"] >= 1 and c["quote"]
        u = body["usage"]
        assert u["cost_usd"] > 0 and u["input_tokens"] > 0 and u["latency_ms"] >= 0
        assert [m["step"] for m in u["models"]] == ["analyze", "draft", "verify"]


def test_validation_error_shape():
    with TestClient(make_app(FakeLLM(latency_ms=1))) as client:
        r = client.post("/v1/plan", json={"scenario": "short"})
        assert r.status_code == 422
        assert r.json()["error"]["type"] == "invalid_request"
        r = client.post("/v1/plan", json={"scenario": "A valid scenario text here", "max_cost_usd": -1})
        assert r.status_code == 422


def test_budget_exceeded_is_402_and_spends_nothing():
    fake = FakeLLM(latency_ms=1)
    with TestClient(make_app(fake)) as client:
        r = client.post("/v1/plan", json={"scenario": "A broker wants to offer API trading to retail clients.", "max_cost_usd": 0.000001})
        assert r.status_code == 402
        assert r.json()["error"]["type"] == "budget_exceeded"
        assert fake.stats["requests"] == 0
        assert client.get("/v1/usage").json()["spent_usd"] == 0


def test_total_budget_from_env(monkeypatch):
    monkeypatch.setenv("PLANNER_TOTAL_BUDGET_USD", "0.0001")
    with TestClient(make_app(FakeLLM(latency_ms=1))) as client:
        r = client.post("/v1/plan", json={"scenario": "A broker wants to offer API trading to retail clients."})
        assert r.status_code == 402


def test_provider_outage_is_clean_502():
    fake = FakeLLM(latency_ms=1, error_rate=1.0)
    with TestClient(make_app(fake)) as client:
        r = client.post("/v1/plan", json={"scenario": "A broker wants to offer API trading to retail clients."})
        assert r.status_code == 502
        assert r.json()["error"]["type"] == "upstream_error"


def test_missing_keys_is_503_naming_them(tmp_path, monkeypatch):
    """A reviewer's first request, before any key is set: a clear error, no provider call."""
    text = (ROOT / "config" / "models.fake.yaml").read_text(encoding="utf-8").replace('api_key_env: ""', "api_key_env: REVIEWER_KEY")
    (tmp_path / "models.yaml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("PLANNER_MODELS_FILE", str(tmp_path / "models.yaml"))
    monkeypatch.delenv("REVIEWER_KEY", raising=False)
    fake = FakeLLM(latency_ms=1)
    with TestClient(make_app(fake)) as client:
        assert client.get("/health").status_code == 200
        r = client.post("/v1/plan", json={"scenario": "A broker wants to offer API trading to retail clients."})
        assert r.status_code == 503, r.text
        assert r.json()["error"]["type"] == "service_unavailable"
        assert "REVIEWER_KEY" in r.json()["error"]["message"]
    assert fake.stats["requests"] == 0


def test_request_id_header_and_models_endpoint():
    with TestClient(make_app(FakeLLM(latency_ms=1))) as client:
        r = client.get("/v1/models", headers={"X-Request-ID": "abc123"})
        assert r.status_code == 200 and r.headers["x-request-id"] == "abc123"
        body = r.json()
        assert body["models"] and "api_key" not in str(body).lower().replace("key_set", "")
        assert set(body["steps"]) == {"analyze", "draft", "verify"}


def test_request_deadline_is_a_clean_504(monkeypatch):
    monkeypatch.setenv("PLANNER_REQUEST_TIMEOUT_S", "0.2")
    with TestClient(make_app(FakeLLM(latency_ms=2000))) as client:
        r = client.post("/v1/plan", json={"scenario": "A broker wants to offer API trading to retail clients."})
        assert r.status_code == 504 and r.json()["error"]["type"] == "upstream_timeout"
        assert client.get("/v1/usage").json()["reserved_usd"] == 0  # cancelled calls released their reservations


def test_unknown_path_and_wrong_method_use_the_error_shape():
    with TestClient(make_app(FakeLLM(latency_ms=1))) as client:
        r = client.get("/v1/nothing")
        assert r.status_code == 404 and r.json()["error"]["type"] == "not_found"
        r = client.get("/v1/plan")
        assert r.status_code == 405 and r.json()["error"]["type"] == "method_not_allowed"


def test_30_parallel_requests_with_failures_exact_totals():
    """30 concurrent requests, 10% injected 500s and 5% 429s: all succeed via retry/fallback,
    and the per-request costs add up exactly to the process ledger.
    (With 2 models x 3 attempts per step, a step only fails if 6 calls in a row fail: 0.15^6.)"""
    fake = FakeLLM(latency_ms=20, error_rate=0.10, rate_429=0.05)
    app = make_app(fake)

    async def main():
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
                rs = await asyncio.gather(*(c.post("/v1/plan", json={"scenario": f"Scenario {i}: broker API for retail algo clients."},
                                                   timeout=60) for i in range(30)))
                usage = (await c.get("/v1/usage")).json()
                return rs, usage

    rs, usage = asyncio.run(main())
    assert all(r.status_code == 200 for r in rs), [r.text for r in rs if r.status_code != 200][:2]
    total = sum(r.json()["usage"]["cost_usd"] for r in rs)
    assert usage["spent_usd"] == pytest.approx(total, abs=30 * 0.5e-6 + 1e-9)  # each cost is rounded to 6 decimals
    assert usage["input_tokens"] == sum(r.json()["usage"]["input_tokens"] for r in rs)
    assert usage["reserved_usd"] == pytest.approx(0)
    assert fake.stats["max_inflight"] > 1  # requests really were concurrent
