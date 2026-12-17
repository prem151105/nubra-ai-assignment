import asyncio

import httpx
import pytest

from compliance_planner_client import (
    AsyncPlannerClient, BudgetExceededError, InvalidRequestError, PlannerClient, PlanResponse, RateLimitedError,
    ServerError, TimeoutError,
)

OK = {
    "plan": [{"step": "Register the algo", "why": "Exchange approval is required",
              "citations": [{"document": "01_x.pdf", "page": 3, "quote": "approval"}]}],
    "not_allowed": [], "open_questions": [{"question": "Is X covered?", "why_unclear": "silent"}],
    "usage": {"cost_usd": 0.004, "input_tokens": 9000, "output_tokens": 1500, "latency_ms": 9000,
              "models": [{"step": "draft", "model": "m"}]},
}


def seq(*responses):
    calls = []

    def handler(request):
        calls.append(request)
        r = responses[min(len(calls) - 1, len(responses) - 1)]
        if isinstance(r, Exception):
            raise r
        status, body, headers = r
        return httpx.Response(status, json=body, headers=headers or {})

    return handler, calls


def err(t, status, headers=None):
    return (status, {"error": {"type": t, "message": t}}, headers)


def client(handler, **kw):
    return PlannerClient("http://x", transport=httpx.MockTransport(handler), backoff_base=0.001, **kw)


def test_success_typed():
    h, calls = seq((200, OK, None))
    r = client(h).plan("A broker wants API trading.", max_cost_usd=0.05)
    assert isinstance(r, PlanResponse) and r.plan[0].citations[0].page == 3 and r.usage.models[0].step == "draft"
    assert calls[0].read() == b'{"scenario":"A broker wants API trading.","max_cost_usd":0.05}'


def test_retries_then_succeeds():
    h, calls = seq(err("rate_limited", 429, {"retry-after": "0"}), err("service_unavailable", 503), (200, OK, None))
    assert client(h).plan("A broker wants API trading.").plan
    assert len(calls) == 3


def test_budget_not_retried():
    h, calls = seq(err("budget_exceeded", 402))
    with pytest.raises(BudgetExceededError) as e:
        client(h).plan("A broker wants API trading.")
    assert len(calls) == 1 and e.value.status == 402


def test_validation_not_retried_and_checked_locally():
    h, calls = seq(err("invalid_request", 422))
    with pytest.raises(InvalidRequestError):
        client(h).plan("A broker wants API trading.")
    assert len(calls) == 1
    with pytest.raises(ValueError):
        client(h).plan("short")


@pytest.mark.parametrize("resp,exc,sent", [
    (err("rate_limited", 429), RateLimitedError, 3),        # nothing charged: retried
    (httpx.ConnectError("refused"), ServerError, 3),        # never reached the server: retried
    (err("upstream_timeout", 504), TimeoutError, 1),        # server already paid: never resent
    (err("upstream_error", 502), ServerError, 1),
    (httpx.ReadTimeout("t"), TimeoutError, 1),              # server may still be working: never resent
])
def test_typed_errors_and_safe_retries(resp, exc, sent):
    h, calls = seq(resp)
    with pytest.raises(exc):
        client(h, max_retries=2).plan("A broker wants API trading.")
    assert len(calls) == sent


def test_default_timeout_outlasts_the_server_deadline():
    from compliance_planner_client.client import DEFAULT_TIMEOUT_S
    assert PlannerClient().timeout == DEFAULT_TIMEOUT_S > 600 and AsyncPlannerClient().timeout > 600


def test_async_client():
    h, calls = seq(err("service_unavailable", 503), (200, OK, None))

    async def main():
        async with AsyncPlannerClient("http://x", transport=httpx.MockTransport(h), backoff_base=0.001) as c:
            return await asyncio.gather(*(c.plan(f"Scenario {i}: broker API.") for i in range(5)))

    rs = asyncio.run(main())
    assert len(rs) == 5 and all(r.usage.cost_usd == 0.004 for r in rs)
