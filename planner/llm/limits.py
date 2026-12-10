"""Rate limiting and cost control.

RateLimiter
    One per configured model. Two token buckets (requests/min and tokens/min)
    refilled continuously. ``acquire`` waits until both buckets can cover the
    call; waiters are served FIFO because the wait happens under the lock.
    After a call, ``adjust`` corrects the token bucket with the real usage.

Budget / CostLedger
    Spending is *reserved* before every call using a worst-case estimate
    (prompt tokens estimated conservatively + the full ``max_tokens`` of
    output) and *settled* with the real cost afterwards. A call whose
    reservation would cross the per-request cap or the global budget is refused
    before any money is spent, so concurrent requests can never jointly
    overspend. All counters are guarded by a lock, so totals stay exact under
    parallel load.
"""
from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass, field

from ..config import Limits, ModelConfig
from .errors import BudgetExceeded


def estimate_tokens(text: str) -> int:
    # ~4 chars/token for English; use 3 to over-estimate (safe for budget reservations).
    return len(text) // 3 + 16


class RateLimiter:
    def __init__(self, limits: Limits, clock=time.monotonic, sleep=asyncio.sleep):
        self.rpm = max(1, limits.requests_per_minute)
        self.tpm = max(1, limits.tokens_per_minute)
        self._req = float(self.rpm)
        self._tok = float(self.tpm)
        self._clock = clock
        self._sleep = sleep
        self._last = clock()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = self._clock()
        dt = now - self._last
        self._last = now
        self._req = min(self.rpm, self._req + dt * self.rpm / 60.0)
        self._tok = min(self.tpm, self._tok + dt * self.tpm / 60.0)

    async def acquire(self, tokens: int) -> float:
        """Block until one request and ``tokens`` tokens are available. Returns seconds waited."""
        tokens = min(tokens, self.tpm)  # a single call larger than the bucket would never fit
        waited = 0.0
        async with self._lock:
            while True:
                self._refill()
                if self._req >= 1 and self._tok >= tokens:
                    self._req -= 1
                    self._tok -= tokens
                    return waited
                need_r = max(0.0, (1 - self._req) * 60.0 / self.rpm)
                need_t = max(0.0, (tokens - self._tok) * 60.0 / self.tpm)
                delay = max(need_r, need_t, 0.01)
                await self._sleep(delay)
                waited += delay

    def adjust(self, estimated: int, actual: int) -> None:
        """Correct the token bucket once the real token count is known (may go negative)."""
        self._tok += estimated - actual


@dataclass
class Reservation:
    amount: float
    request: "RequestBudget | None"


class CostLedger:
    """Process-wide spend tracker with an optional hard total budget."""

    def __init__(self, total_budget_usd: float | None = None):
        self.total_budget = total_budget_usd
        self._lock = threading.Lock()
        self.spent = 0.0
        self.reserved = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.calls = 0

    @property
    def remaining(self) -> float | None:
        if self.total_budget is None:
            return None
        return self.total_budget - self.spent - self.reserved

    def reserve(self, amount: float, request: "RequestBudget | None") -> Reservation:
        with self._lock:
            if request is not None:
                req_left = request.cap - request.spent - request.reserved if request.cap is not None else None
                if req_left is not None and amount > req_left + 1e-12:
                    raise BudgetExceeded(
                        f"next model call could cost up to ${amount:.4f} but only ${max(req_left, 0):.4f} "
                        f"of the per-request cap (${request.cap:.4f}) is left"
                    )
            if self.total_budget is not None and amount > self.total_budget - self.spent - self.reserved + 1e-12:
                raise BudgetExceeded(
                    f"total budget exhausted: ${self.spent:.4f} spent + ${self.reserved:.4f} reserved of "
                    f"${self.total_budget:.4f}; next call needs up to ${amount:.4f}"
                )
            self.reserved += amount
            if request is not None:
                request.reserved += amount
            return Reservation(amount, request)

    def settle(self, r: Reservation, actual_cost: float, input_tokens: int = 0, output_tokens: int = 0, count_call: bool = True) -> None:
        with self._lock:
            self.reserved -= r.amount
            self.spent += actual_cost
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            if count_call:
                self.calls += 1
            if r.request is not None:
                r.request.reserved -= r.amount
                r.request.spent += actual_cost

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "spent_usd": round(self.spent, 6),
                "reserved_usd": round(self.reserved, 6),
                "total_budget_usd": self.total_budget,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "calls": self.calls,
            }


@dataclass
class RequestBudget:
    cap: float | None
    spent: float = 0.0
    reserved: float = 0.0


@dataclass
class CallRecord:
    step: str
    model: str
    input_tokens: int
    output_tokens: int
    cost_usd: float  # nominal cost (what the call costs at list price, even if served from cache)
    billed_usd: float  # what was actually spent (0 for cache hits)
    latency_ms: float
    cached: bool
    attempts: int


@dataclass
class UsageTracker:
    """Per-request usage. Calls inside one request may run concurrently, hence the lock."""

    calls: list[CallRecord] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, rec: CallRecord) -> None:
        with self._lock:
            self.calls.append(rec)

    def note(self, msg: str) -> None:
        with self._lock:
            self.errors.append(msg)

    @property
    def cost(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def billed(self) -> float:
        return sum(c.billed_usd for c in self.calls)

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)


def worst_case_cost(cfg: ModelConfig, prompt_chars_text: str, max_tokens: int) -> float:
    return cfg.price.cost(estimate_tokens(prompt_chars_text), max_tokens)
