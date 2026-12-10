import asyncio
import random

import pytest

from planner.config import Limits
from planner.llm.errors import BudgetExceeded
from planner.llm.limits import CostLedger, RateLimiter, RequestBudget


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    async def sleep(self, s):
        self.t += s
        await asyncio.sleep(0)


def test_rate_limiter_never_exceeds_rpm():
    clock = FakeClock()
    lim = RateLimiter(Limits(requests_per_minute=60, tokens_per_minute=10**9), clock=clock, sleep=clock.sleep)
    stamps = []

    async def worker():
        await lim.acquire(10)
        stamps.append(clock.t)

    async def main():
        await asyncio.gather(*(worker() for _ in range(300)))

    asyncio.run(main())
    stamps.sort()
    # In any 60 s window at most 60 (+ the initial full bucket of 60) requests.
    for i, t in enumerate(stamps):
        in_window = sum(1 for s in stamps if t <= s < t + 60)
        assert in_window <= 120
    # Long-run rate: 300 requests need about (300 - 60) seconds at 1 req/s.
    assert stamps[-1] >= 235


def test_rate_limiter_token_bucket():
    clock = FakeClock()
    lim = RateLimiter(Limits(requests_per_minute=10**6, tokens_per_minute=6000), clock=clock, sleep=clock.sleep)

    async def main():
        for _ in range(10):
            await lim.acquire(3000)

    asyncio.run(main())
    # 30,000 tokens at 6,000/min with a 6,000 starting bucket -> >= 4 minutes.
    assert clock.t >= 240 - 1e-6


def test_ledger_never_overspends_under_concurrency():
    ledger = CostLedger(total_budget_usd=1.0)
    refused = 0

    async def call(i):
        nonlocal refused
        try:
            r = ledger.reserve(0.03, None)
        except BudgetExceeded:
            refused += 1
            return
        await asyncio.sleep(random.random() / 100)
        ledger.settle(r, 0.03 * random.random(), 10, 5)  # actual <= reserved

    async def main():
        await asyncio.gather(*(call(i) for i in range(500)))

    asyncio.run(main())
    snap = ledger.snapshot()
    assert snap["spent_usd"] <= 1.0
    assert abs(ledger.reserved) < 1e-9
    assert snap["input_tokens"] == 10 * (500 - refused)
    assert snap["output_tokens"] == 5 * (500 - refused)
    assert refused > 0


def test_request_cap_refuses_before_spending():
    ledger = CostLedger(None)
    req = RequestBudget(cap=0.05)
    r = ledger.reserve(0.04, req)
    ledger.settle(r, 0.04)
    with pytest.raises(BudgetExceeded):
        ledger.reserve(0.02, req)
    assert ledger.spent == pytest.approx(0.04)
    assert req.spent == pytest.approx(0.04)
