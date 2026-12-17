"""The model router: every LLM call in the system goes through ``Router.call``.

For one step it walks the step's model chain (primary, then fallbacks). For
each model it:

1. skips the model if its circuit breaker is open (repeated recent failures)
   or its API key is not set;
2. reserves the worst-case cost in the ledger (refuses cleanly if a cap would
   be crossed);
3. waits for the model's RPM/TPM rate limiter;
4. calls the provider with a timeout;
5. on rate-limit / timeout / 5xx: retries with exponential backoff + jitter
   (honouring Retry-After), then falls through to the next model;
6. on success: settles the real cost, corrects the token bucket, records usage.

An optional on-disk response cache is used by ``optimize``/``eval`` so that
re-running a combination that shares a prefix with an earlier one (same
analyze model, same draft model, ...) costs nothing.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import time
from collections import deque
from pathlib import Path

import httpx

from ..config import ModelConfig
from .errors import (BudgetExceeded, ConfigError, ProviderError, RateLimited, ServiceUnavailable, UpstreamError,
                     UpstreamTimeout)
from .limits import CallRecord, CostLedger, RateLimiter, RequestBudget, UsageTracker, estimate_tokens
from .adapters import Completion, ModelAdapter, make_adapter

log = logging.getLogger("planner.router")


class CircuitBreaker:
    """Opens when a model's *failure rate* over its recent calls is very high.

    An earlier version opened after N consecutive failures. Under parallel load
    that misfired: with 30 requests in flight, failures from different requests
    interleave, so a 30% transient error rate produced "N in a row" within
    milliseconds and every model's circuit opened at once. A rate over a window
    with a minimum number of calls only trips when the provider is really down.

    Second pitfall, also found under load: failures come back fast (an
    instant 500) while successes take seconds, so in a burst the first
    *completed* calls are nearly all failures. The rate is therefore measured
    against calls *started* in the time window, which includes the in-flight
    calls that will succeed.
    """

    def __init__(self, window_s: float = 30.0, min_calls: int = 10, failure_rate: float = 0.8, cooldown_s: float = 15.0):
        self.window_s = window_s
        self.min_calls = min_calls
        self.failure_rate = failure_rate
        self.cooldown_s = cooldown_s
        self.starts: deque[float] = deque()
        self.failures: deque[float] = deque()
        self.open_until = 0.0

    def is_open(self) -> bool:
        return time.monotonic() < self.open_until

    def open_for(self, seconds: float) -> None:
        self.open_until = max(self.open_until, time.monotonic() + seconds)
        self.starts.clear()
        self.failures.clear()

    def _trim(self, now: float) -> None:
        for q in (self.starts, self.failures):
            while q and now - q[0] > self.window_s:
                q.popleft()

    def started(self) -> None:
        self.starts.append(time.monotonic())

    def record(self, ok: bool) -> None:
        now = time.monotonic()
        self._trim(now)
        if ok:
            return
        self.failures.append(now)
        n = len(self.starts)
        if n >= self.min_calls and len(self.failures) / n >= self.failure_rate:
            self.open_for(self.cooldown_s)


class ResponseCache:
    def __init__(self, path: Path):
        self.path = path
        path.mkdir(parents=True, exist_ok=True)

    def _file(self, key: str) -> Path:
        return self.path / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict | None:
        f = self._file(key)
        if f.exists():
            try:
                return json.loads(f.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def put(self, key: str, value: dict) -> None:
        f = self._file(key)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(f)


class Router:
    def __init__(
        self,
        models: dict[str, ModelConfig],
        ledger: CostLedger,
        *,
        max_retries: int = 3,
        backoff_base_s: float = 0.5,
        backoff_max_s: float = 20.0,
        cache: ResponseCache | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_connections: int = 100,
    ):
        self.models = models
        self.ledger = ledger
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self.cache = cache
        self.client = httpx.AsyncClient(
            transport=transport,
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_connections),
        )
        self.adapters: dict[str, ModelAdapter] = {mid: make_adapter(cfg, self.client) for mid, cfg in models.items()}
        self.limiters = {mid: RateLimiter(cfg.limits) for mid, cfg in models.items()}
        self.breakers = {mid: CircuitBreaker() for mid in models}
        # max_concurrent is per key (per account): a model with three keys gets three times the slots.
        self.slots = {mid: asyncio.Semaphore(cfg.limits.max_concurrent * max(1, len(cfg.api_keys)))
                      for mid, cfg in models.items() if cfg.limits.max_concurrent}
        # Callbacks invoked with every CallRecord (used by the optimizer to learn token profiles).
        self.listeners: list = []

    def _record(self, usage: UsageTracker, rec: CallRecord) -> None:
        usage.add(rec)
        for fn in self.listeners:
            fn(rec)

    async def aclose(self) -> None:
        await self.client.aclose()

    def _cache_key(self, cfg: ModelConfig, system: str, user: str, max_tokens: int) -> str:
        h = hashlib.sha256()
        for part in (cfg.base_url, cfg.model, json.dumps(cfg.extra_body, sort_keys=True), str(max_tokens), system, user):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    async def call(
        self,
        *,
        step: str,
        chain: list[str],
        system: str,
        user: str,
        max_tokens: int,
        json_mode: bool,
        budget: RequestBudget | None,
        usage: UsageTracker,
        validate=None,
        max_retries: int | None = None,
        hedge_after_s: float | None = None,
    ) -> Completion:
        """``validate(text)`` may raise ValueError to reject an unusable answer (e.g. bad JSON);
        that counts as a retryable failure of that model."""
        if not chain:
            raise ConfigError(f"no models configured for step {step!r}")
        last: ProviderError | None = None
        usable, open_circuit, missing_keys = [], [], []
        for model_id in chain:
            cfg = self.models.get(model_id)
            if cfg is None:
                usage.note(f"{step}: unknown model {model_id}")
            elif cfg.needs_key and self.adapters[model_id].api_key is None:
                envs = " / ".join(cfg.key_envs)
                state = "not set" if not cfg.api_keys else "rejected or out of quota"
                usage.note(f"{step}: skipped {model_id} ({envs} {state})")
                last = ProviderError(f"{envs} {state}", kind="auth", retryable=False)
                if not cfg.api_keys:
                    missing_keys.extend(cfg.key_envs)
            elif self.breakers[model_id].is_open():
                usage.note(f"{step}: skipped {model_id} (circuit open)")
                open_circuit.append(model_id)
            else:
                usable.append(model_id)
        if not usable and not open_circuit and missing_keys:
            keys = ", ".join(dict.fromkeys(missing_keys))
            raise ServiceUnavailable(f"step {step}: no model can be called; set at least one of these environment "
                                     f"variables (e.g. in .env): {keys}")
        if not usable and open_circuit:
            # Every circuit is open. Rather than fail without trying, probe the model whose
            # circuit closes soonest (half-open): if the provider has recovered, we succeed.
            usable = [min(open_circuit, key=lambda m: self.breakers[m].open_until)]
            usage.note(f"{step}: all circuits open; probing {usable[0]}")
        usable = self._by_free_capacity(usable, usage, step)
        args = (step, system, user, max_tokens, json_mode, budget, usage, validate, max_retries, last)
        if not hedge_after_s or len(usable) < 2:
            return await self._run_chain(usable, *args)
        return await self._hedged(usable, hedge_after_s, args)

    def _by_free_capacity(self, usable: list[str], usage: UsageTracker, step: str) -> list[str]:
        """Spill-over: when a model's concurrency slots are all taken, models further down the
        chain that have room go first, so a burst is spread over the chain's real capacity
        instead of queueing behind one model. Order within each group is unchanged."""
        full = [m for m in usable if m in self.slots and self.slots[m].locked()]
        if not full or len(full) == len(usable):
            return usable
        usage.note(f"{step}: {', '.join(full)} at max_concurrent; spilling over")
        return [m for m in usable if m not in full] + full

    async def _hedged(self, usable: list[str], hedge_after_s: float, args) -> Completion:
        """Hedged request: if the first model has not answered after ``hedge_after_s``, the rest of
        the chain starts in parallel and the first valid answer wins; the other call is cancelled
        (its prompt cost is still charged). A hung provider therefore costs seconds, not minutes."""
        step, usage = args[0], args[6]
        first = asyncio.create_task(self._run_chain(usable[:1], *args))
        tasks = [first]
        try:
            done, _ = await asyncio.wait({first}, timeout=hedge_after_s)
            if first in done and first.exception() is None:
                return first.result()
            usage.note(f"{step}: {usable[0]} {'failed' if first.done() else 'still running'} after "
                        f"{hedge_after_s:.0f}s; starting {usable[1]} in parallel")
            log.info("step=%s hedging: %s slow or failed, starting %s", step, usable[0], usable[1])
            backup = asyncio.create_task(self._run_chain(usable[1:], *args))
            tasks.append(backup)
            pending = {t for t in tasks if not t.done()}
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for t in done:
                    if t.exception() is None:
                        return t.result()
            raise backup.exception()
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _run_chain(self, usable, step, system, user, max_tokens, json_mode, budget, usage, validate, max_retries,
                         last: ProviderError | None) -> Completion:
        budget_error: BudgetExceeded | None = None
        for model_id in usable:
            cfg = self.models[model_id]
            mt = min(max_tokens, cfg.max_output_tokens)

            key = self._cache_key(cfg, system, user, mt) if self.cache else None
            if key:
                hit = self.cache.get(key)
                if hit and (validate is None or _valid(validate, hit["text"])):
                    cost = cfg.price.cost(hit["input_tokens"], hit["output_tokens"])
                    self._record(usage, CallRecord(step, model_id, hit["input_tokens"], hit["output_tokens"], cost, 0.0, hit.get("latency_ms", 0.0), True, 0))
                    return Completion(hit["text"], hit["input_tokens"], hit["output_tokens"], model_id)

            try:
                return await self._call_model(step, cfg, system, user, mt, json_mode, budget, usage, validate, key,
                                              max_retries or self.max_retries)
            except BudgetExceeded as e:
                # This model's worst case does not fit what is left; nothing was spent. A cheaper
                # model further down the chain may still fit.
                budget_error = e
                usage.note(f"{step}: skipped {model_id} ({e})")
                continue
            except ProviderError as e:
                last = e
                usage.note(f"{step}: {model_id} failed ({e.kind}): {str(e)[:160]}")
                log.warning("step=%s model=%s failed kind=%s; trying next model", step, model_id, e.kind)
                continue
        if budget_error is not None and (last is None or last.kind == "auth"):
            raise budget_error
        if last is None:
            raise UpstreamError(f"step {step}: no usable model (all circuits open or unknown)")
        if last.kind in ("rate_limit", "quota"):
            raise RateLimited(f"step {step}: every model in the chain is rate limited ({last.kind}): {str(last)[:200]}")
        if last.kind == "timeout":
            raise UpstreamTimeout(f"step {step}: every model in the chain timed out")
        raise UpstreamError(f"step {step}: every model in the chain failed; last error: {last}")

    async def _call_model(self, step, cfg, system, user, max_tokens, json_mode, budget, usage, validate, cache_key, max_retries) -> Completion:
        prompt = system + "\n" + user
        est_in = estimate_tokens(prompt)
        worst = cfg.price.cost(est_in, max_tokens)
        breaker = self.breakers[cfg.id]
        last: ProviderError | None = None
        for attempt in range(1, max_retries + 1):
            reservation = self.ledger.reserve(worst, budget)  # raises BudgetExceeded before spending
            settled = sent = False
            t_call = time.perf_counter()
            try:
                ticket = await self.limiters[cfg.id].acquire(est_in + max_tokens)
                t_call = time.perf_counter()
                breaker.started()
                sent = True
                slot = self.slots.get(cfg.id)
                if slot is None:
                    comp = await self.adapters[cfg.id].complete(system, user, max_tokens, json_mode)
                else:
                    async with slot:
                        comp = await self.adapters[cfg.id].complete(system, user, max_tokens, json_mode)
                in_tok = comp.input_tokens or est_in
                out_tok = comp.output_tokens or estimate_tokens(comp.text)
                cost = cfg.price.cost(in_tok, out_tok)
                self.ledger.settle(reservation, cost, in_tok, out_tok)
                settled = True
                self.limiters[cfg.id].adjust(ticket, in_tok + out_tok)
                if validate is not None:
                    try:
                        validate(comp.text)
                    except ValueError as ve:
                        # We paid for it, but it is unusable. Treat as a retryable model failure.
                        self._record(usage, CallRecord(step, cfg.id, in_tok, out_tok, cost, cost, (time.perf_counter() - t_call) * 1000, False, attempt))
                        raise ProviderError(f"unusable output: {ve}", kind="bad_output", retryable=attempt < 2) from ve
                latency = (time.perf_counter() - t_call) * 1000
                self._record(usage, CallRecord(step, cfg.id, in_tok, out_tok, cost, cost, latency, False, attempt))
                breaker.record(True)
                if cache_key:
                    self.cache.put(cache_key, {"text": comp.text, "input_tokens": in_tok, "output_tokens": out_tok, "latency_ms": latency})
                return Completion(comp.text, in_tok, out_tok, cfg.id)
            except ProviderError as e:
                if not settled:
                    # Failed calls are normally not billed; a timeout might be, so charge the
                    # prompt estimate to stay on the safe side of the budget.
                    charge = cfg.price.cost(est_in, 0) if e.kind == "timeout" else 0.0
                    self.ledger.settle(reservation, charge, est_in if charge else 0, count_call=False)
                    if charge:  # the request's own usage must show it too, so its total matches the ledger
                        self._record(usage, CallRecord(step, cfg.id, est_in, 0, charge, charge,
                                                       (time.perf_counter() - t_call) * 1000 if sent else 0.0, False, attempt))
                breaker.record(False)
                if e.kind == "quota":
                    # Daily quota gone: stop sending this model traffic until it resets (max 1h, then re-probe).
                    breaker.open_for(min(e.retry_after or 600.0, 3600.0))
                last = e
                # A timed-out provider rarely answers on a second try within the same minutes,
                # and each try costs a full timeout: move to the next model instead.
                if not e.retryable or e.kind == "timeout" or attempt == max_retries or breaker.is_open():
                    raise
                delay = min(self.backoff_max_s, self.backoff_base_s * 2 ** (attempt - 1))
                if e.retry_after:
                    delay = min(self.backoff_max_s, max(delay, e.retry_after))
                delay *= 0.75 + random.random() * 0.5  # jitter so 25 clients do not retry in lockstep
                usage.note(f"{step}: {cfg.id} attempt {attempt} {e.kind}; retrying in {delay:.2f}s")
                await asyncio.sleep(delay)
            except BaseException:
                # Cancellation (deadline, losing hedge) or unexpected error: release the reservation so
                # it does not leak. A call already sent may still be billed: charge the prompt estimate.
                if not settled:
                    charge = cfg.price.cost(est_in, 0) if sent else 0.0
                    self.ledger.settle(reservation, charge, est_in if sent else 0, count_call=False)
                    if charge:
                        self._record(usage, CallRecord(step, cfg.id, est_in, 0, charge, charge,
                                                       (time.perf_counter() - t_call) * 1000, False, attempt))
                raise
        raise last or ProviderError("unreachable", kind="server", retryable=False)


def _valid(validate, text: str) -> bool:
    try:
        validate(text)
        return True
    except ValueError:
        return False
