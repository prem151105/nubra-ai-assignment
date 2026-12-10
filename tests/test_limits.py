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


def test_rate_limiter_never_exceeds_rpm_in_any_sliding_window():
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
    # Strict: in every 60 s window at most 60 requests (a token bucket allows ~120 here).
    for t in stamps:
        assert sum(1 for s in stamps if t <= s < t + 60) <= 60
    assert stamps[-1] >= 4 * 60  # 300 requests at 60/min need 4+ minutes


def test_rate_limiter_token_window_and_adjust():
    clock = FakeClock()
    lim = RateLimiter(Limits(requests_per_minute=10**6, tokens_per_minute=6000), clock=clock, sleep=clock.sleep)

    async def main():
        for _ in range(4):
            t = await lim.acquire(3000)      # estimate
            lim.adjust(t, 1000)              # real usage was lower: frees window capacity
        assert clock.t == 0                  # 4 x 1000 real tokens fit in one window
        await lim.acquire(2000)              # 4000 + 2000 = 6000: still fits
        assert clock.t == 0
        await lim.acquire(1)                 # window full -> waits for the oldest grant to expire
        assert clock.t >= 60

    asyncio.run(main())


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
