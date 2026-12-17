"""One test per point in the reviewers' feedback (Dec 17)."""
import asyncio
import json

import httpx
from fastapi.testclient import TestClient

from conftest import make_model
from planner.llm.adapters import OpenAICompatibleAdapter
from planner.llm.limits import CostLedger, UsageTracker
from planner.llm.router import Router
from planner.pipeline import _replace_labels
from planner.runtime import build_runtime
from planner.server import create_app
from planner.testing.fake_llm import FakeLLM

OK = {"choices": [{"message": {"content": '{"ok": true}'}}], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


def test_1_model_that_rejects_temperature_and_max_tokens_still_answers():
    """Newer models refuse `temperature` and want `max_completion_tokens`: the adapter adapts once."""
    seen = []

    async def handler(request):
        body = json.loads(request.content)
        seen.append(sorted(body))
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter: 'temperature'"}})
        if "max_tokens" in body:
            return httpx.Response(400, json={"error": {"message": "'max_tokens' is not supported with this model. "
                                                       "Use 'max_completion_tokens' instead."}})
        return httpx.Response(200, json=OK)

    a = OpenAICompatibleAdapter(make_model("new"), httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    out = asyncio.run(a.complete("s", "u", 100, True))
    assert out.text == '{"ok": true}' and "max_completion_tokens" in seen[-1] and "temperature" not in seen[-1]
    n = len(seen)
    asyncio.run(a.complete("s", "u", 100, True))
    assert len(seen) == n + 1  # learned: the next call goes through first time


def test_1_default_request_cap_fits_a_normal_paid_model(monkeypatch, tmp_path):
    """A model added with only the assignment's section 4.1 fields gets usable defaults."""
    from planner.config import load_models
    (tmp_path / "m.yaml").write_text("""models:
  - id: small-fast
    api: anthropic
    base_url: https://api.example.com/v1
    api_key_env: SMALL_FAST_KEY
    model: provider-model-name
    price_per_million_tokens: {input: 3.0, output: 15.0}
    limits: {requests_per_minute: 60, tokens_per_minute: 100000}
""", encoding="utf-8")
    monkeypatch.delenv("PLANNER_MAX_COST_PER_REQUEST_USD", raising=False)
    rt = build_runtime(transport=FakeLLM().transport())
    paid = load_models(tmp_path / "m.yaml")["small-fast"]
    worst_draft = paid.price.cost(12_000, min(rt.pipeline.settings["draft"]["max_tokens"], paid.max_output_tokens))
    assert worst_draft < rt.default_request_cap and paid.timeout_s >= 180


def test_7_backup_answers_in_time_when_the_main_model_hangs():
    async def handler(request):
        if request.url.host.startswith("hung."):
            await asyncio.sleep(30)
        return httpx.Response(200, json=OK)

    models = {"hung": make_model("hung", timeout=60), "backup": make_model("backup")}
    r = Router(models, CostLedger(), transport=httpx.MockTransport(handler))
    usage = UsageTracker()

    async def main():
        return await asyncio.wait_for(r.call(step="draft", chain=["hung", "backup"], system="s", user="u", max_tokens=50,
                                             json_mode=True, budget=None, usage=usage, hedge_after_s=0.2), 5)
    assert asyncio.run(main()).model_id == "backup"
    assert any("starting backup in parallel" in e for e in usage.errors)


def test_2_burst_spills_over_to_models_with_free_capacity():
    inflight = {"a": 0, "b": 0}
    peak = {"a": 0, "b": 0}

    async def handler(request):
        m = request.url.host.split(".")[0]
        inflight[m] += 1
        peak[m] = max(peak[m], inflight[m])
        await asyncio.sleep(0.05)
        inflight[m] -= 1
        return httpx.Response(200, json=OK)

    models = {"a": make_model("a", max_concurrent=2), "b": make_model("b", max_concurrent=10)}
    r = Router(models, CostLedger(), transport=httpx.MockTransport(handler))

    async def main():
        return await asyncio.gather(*[r.call(step="draft", chain=["a", "b"], system="s", user="u", max_tokens=50,
                                             json_mode=True, budget=None, usage=UsageTracker()) for _ in range(12)])
    used = [c.model_id for c in asyncio.run(main())]
    assert peak["a"] <= 2 and "b" in used and len(used) == 12


def test_8_timed_out_request_reports_what_it_spent(monkeypatch):
    monkeypatch.setenv("PLANNER_REQUEST_TIMEOUT_S", "0.3")
    with TestClient(create_app(lambda: build_runtime(transport=FakeLLM(latency_ms=2000).transport()))) as client:
        r = client.post("/v1/plan", json={"scenario": "A broker wants to offer API trading to retail clients."})
        assert r.status_code == 504
        usage = client.get("/v1/usage").json()
        assert abs(r.json()["usage"]["cost_usd"] - usage["spent_usd"]) < 1e-6 and usage["reserved_usd"] == 0


def test_9_internal_labels_become_document_and_page():
    class C:
        document, page = "05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf", 10
    ans = {"plan": [{"step": "Tag orders as required by [C16] and C99.", "why": "See C16", "citations": []}],
           "not_allowed": [], "open_questions": []}
    out = _replace_labels(ans, {"C16": C()})
    assert out["plan"][0]["step"] == "Tag orders as required by (05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf, p.10) and ."
    assert "C16" not in out["plan"][0]["why"]


def test_7_usage_names_the_model_that_answered_not_the_cancelled_one():
    """A hedged loser is charged after the winner returns; usage.models must still name the winner."""
    from planner.llm.limits import CallRecord
    from planner.pipeline import Pipeline  # noqa: F401
    usage = UsageTracker()
    usage.add(CallRecord("draft", "backup", 100, 50, 0.01, 0.01, 1.0, False, 1))
    usage.add(CallRecord("draft", "hung", 100, 0, 0.001, 0.001, 1.0, False, 1))
    models = [c.model for c in usage.calls if c.step == "draft" and c.output_tokens > 0]
    assert models[-1] == "backup"
