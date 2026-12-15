import asyncio
import json

import httpx
import pytest

from planner.llm.errors import BudgetExceeded, RateLimited, UpstreamError, UpstreamTimeout
from planner.llm.limits import CostLedger, RequestBudget, UsageTracker
from planner.llm.router import Router

OK = {"choices": [{"message": {"content": '{"ok": true}'}}], "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}


def scripted(responses_by_host):
    """responses_by_host: host -> list of (status, body|'hang', headers); last entry repeats."""
    calls = {h: 0 for h in responses_by_host}

    async def handler(request: httpx.Request):
        host = request.url.host.split(".")[0]
        seq = responses_by_host[host]
        i = min(calls[host], len(seq) - 1)
        calls[host] += 1
        status, body, headers = seq[i]
        if body == "hang":
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(status, json=body, headers=headers or {})

    return httpx.MockTransport(handler), calls


def run(router, **kw):
    usage = UsageTracker()
    args = dict(step="draft", chain=["a", "b"], system="s", user="u", max_tokens=100, json_mode=True, budget=None, usage=usage)
    args.update(kw)
    return asyncio.run(router.call(**args)), usage


def test_retry_then_success(two_models):
    t, calls = scripted({"a": [(500, {"e": 1}, None), (200, OK, None)], "b": [(200, OK, None)]})
    r = Router(two_models, CostLedger(), backoff_base_s=0.001, transport=t)
    comp, usage = run(r)
    assert comp.model_id == "a" and calls["a"] == 2 and calls["b"] == 0
    assert usage.calls[0].attempts == 2


def test_fallback_on_persistent_429(two_models):
    t, calls = scripted({"a": [(429, {"e": 1}, {"retry-after": "0"})], "b": [(200, OK, None)]})
    r = Router(two_models, CostLedger(), max_retries=3, backoff_base_s=0.001, transport=t)
    comp, usage = run(r)
    assert comp.model_id == "b"
    assert calls["a"] == 3  # retried, then fell back
    assert any("failed (rate_limit)" in e for e in usage.errors)


def test_daily_quota_goes_straight_to_fallback_and_opens_circuit(two_models):
    body = {"error": {"message": "Quota exceeded ... requests per day ... Please retry in 16h22m57s."}}
    t, calls = scripted({"a": [(429, body, None)], "b": [(200, OK, None)]})
    r = Router(two_models, CostLedger(), max_retries=3, backoff_base_s=0.001, transport=t)
    comp, _ = run(r)
    assert comp.model_id == "b" and calls["a"] == 1  # no pointless retries
    comp2, usage2 = run(r)
    assert calls["a"] == 1  # circuit open: model a not even tried
    assert any("circuit open" in e for e in usage2.errors)


def test_timeout_then_fallback(two_models):
    t, calls = scripted({"a": [(200, "hang", None)], "b": [(200, OK, None)]})
    r = Router(two_models, CostLedger(), max_retries=2, backoff_base_s=0.001, transport=t)
    comp, _ = run(r)
    assert comp.model_id == "b" and calls["a"] == 1  # a timeout is not retried on the same model


def test_all_fail_raises_typed_errors(two_models):
    t, _ = scripted({"a": [(200, "hang", None)], "b": [(200, "hang", None)]})
    r = Router(two_models, CostLedger(), max_retries=1, transport=t)
    with pytest.raises(UpstreamTimeout):
        run(r)
    t, _ = scripted({"a": [(429, {}, {"retry-after": "0"})], "b": [(429, {}, {"retry-after": "0"})]})
    r = Router(two_models, CostLedger(), max_retries=1, transport=t)
    with pytest.raises(RateLimited):
        run(r)
    t, _ = scripted({"a": [(400, {}, None)], "b": [(500, {}, None)]})
    r = Router(two_models, CostLedger(), max_retries=1, transport=t)
    with pytest.raises(UpstreamError):
        run(r)


def test_budget_refused_before_any_http_call(two_models):
    t, calls = scripted({"a": [(200, OK, None)], "b": [(200, OK, None)]})
    r = Router(two_models, CostLedger(), transport=t)
    with pytest.raises(BudgetExceeded):
        run(r, budget=RequestBudget(cap=1e-9))
    assert calls["a"] == 0 and calls["b"] == 0


def test_invalid_json_output_falls_back(two_models):
    bad = {"choices": [{"message": {"content": "not json"}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    t, calls = scripted({"a": [(200, bad, None)], "b": [(200, OK, None)]})
    r = Router(two_models, CostLedger(), transport=t)

    def validate(text):
        json.loads(text) if text.startswith("{") else (_ for _ in ()).throw(ValueError("bad"))

    comp, usage = run(r, validate=validate)
    assert comp.model_id == "b"
    # The unusable answer was still paid for and is accounted.
    assert sum(1 for c in usage.calls if c.model == "a") >= 1


def test_thinking_tokens_billed_as_output(two_models):
    body = {"choices": [{"message": {"content": "{}"}}], "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 180}}
    t, _ = scripted({"a": [(200, body, None)], "b": [(200, body, None)]})
    r = Router(two_models, CostLedger(), transport=t)
    comp, usage = run(r)
    assert comp.output_tokens == 171  # Gemini reports thinking only in total_tokens


def test_parallel_cost_totals_are_exact(two_models):
    t, _ = scripted({"a": [(200, OK, None)], "b": [(200, OK, None)]})
    ledger = CostLedger(total_budget_usd=10)
    r = Router(two_models, ledger, transport=t)

    async def main():
        trackers = [UsageTracker() for _ in range(200)]
        await asyncio.gather(*(r.call(step="draft", chain=["a"], system="s", user="u", max_tokens=100, json_mode=False,
                                      budget=None, usage=u) for u in trackers))
        return trackers

    trackers = asyncio.run(main())
    per_call = two_models["a"].price.cost(100, 10)
    assert ledger.spent == pytest.approx(200 * per_call)
    assert sum(u.cost for u in trackers) == pytest.approx(ledger.spent)
    assert ledger.input_tokens == 200 * 100 and ledger.output_tokens == 200 * 10
    assert ledger.reserved == pytest.approx(0)
