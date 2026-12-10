"""Load test: N parallel /v1/plan requests, checking rate limits and cost accounting.

Two modes:
  python scripts/load_test.py --url http://localhost:8000 -n 50           # against a running service
  python scripts/load_test.py --fake -n 50 --error-rate 0.1 --rate-429 0.05 --fake-rpm 120
        # in-process: planner + fake OpenAI-compatible models with injected failures
        # and a provider-side RPM limit (requests over it get 429 and are counted as violations)

Checks printed at the end:
  * every request got 200 or a clean typed error (no 500s / crashes)
  * sum of per-request usage.cost_usd == server ledger spend (/v1/usage), reserved == 0
  * (fake mode) provider-side RPM violations == 0
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCENARIOS = [json.loads(l)["scenario"] for l in (ROOT / "eval" / "scenarios.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]


async def fire(client: httpx.AsyncClient, n: int, max_cost: float | None) -> list[tuple[int, dict, float]]:
    async def one(i: int):
        body = {"scenario": SCENARIOS[i % len(SCENARIOS)]}
        if max_cost:
            body["max_cost_usd"] = max_cost
        t = time.perf_counter()
        try:
            r = await client.post("/v1/plan", json=body, timeout=600)
            return r.status_code, r.json(), time.perf_counter() - t
        except Exception as e:  # noqa: BLE001 - a load test reports, it does not crash
            return -1, {"error": {"type": "client_exception", "message": repr(e)}}, time.perf_counter() - t

    return await asyncio.gather(*(one(i) for i in range(n)))


def report(results, usage, fake_stats=None, wall=0.0) -> dict:
    codes = Counter(c for c, _, _ in results)
    ok = [(b, t) for c, b, t in results if c == 200]
    errs = Counter(b.get("error", {}).get("type") for c, b, _ in results if c != 200)
    lat = sorted(t for _, _, t in results)
    # Failed requests report what they spent too (error body "usage"), so everything must add up.
    total = sum((b.get("usage") or {}).get("cost_usd", 0.0) for c, b, _ in results)
    out = {
        "requests": len(results), "status_codes": dict(codes), "error_types": dict(errs), "wall_s": round(wall, 1),
        "p50_s": round(statistics.median(lat), 2), "p95_s": round(lat[int(0.95 * (len(lat) - 1))], 2),
        "sum_request_cost_usd": round(total, 6), "ledger_spent_usd": usage.get("spent_usd"),
        "ledger_reserved_usd": usage.get("reserved_usd"),
        "cost_totals_match": abs(total - usage.get("spent_usd", 0)) <= 1e-6 * len(results),  # per-request values are rounded to 6 dp
        "unclean_failures": codes.get(500, 0) + codes.get(-1, 0),
    }
    if fake_stats:
        out["provider"] = {k: fake_stats[k] for k in ("requests", "ok", "e500", "e429", "rpm_violations", "max_inflight")}
    return out


async def run_fake(args) -> dict:
    os.environ.setdefault("PLANNER_MODELS_FILE", str(ROOT / "config" / "models.fake.yaml"))
    os.environ.setdefault("PLANNER_SELECTED_FILE", str(ROOT / "config" / "selected.fake.yaml"))
    os.environ.setdefault("PLANNER_BACKOFF_BASE_S", "0.2")
    from planner.runtime import build_runtime
    from planner.server import create_app
    from planner.testing.fake_llm import FakeLLM

    fake = FakeLLM(latency_ms=args.latency_ms, error_rate=args.error_rate, rate_429=args.rate_429, rpm=args.fake_rpm)

    def factory():
        rt = build_runtime(transport=fake.transport(), total_budget=args.total_budget)
        if args.fake_rpm:
            # Configure the planner with the provider's real limit, as a user would in models.yaml.
            from planner.config import Limits
            from planner.llm.limits import RateLimiter
            for mid in rt.router.limiters:
                rt.router.limiters[mid] = RateLimiter(Limits(args.fake_rpm, 10**9))
        return rt

    app = create_app(factory)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://planner") as c:
            t = time.perf_counter()
            res = await fire(c, args.n, args.max_cost)
            wall = time.perf_counter() - t
            usage = (await c.get("/v1/usage")).json()
    return report(res, usage, fake.stats, wall)


async def run_url(args) -> dict:
    async with httpx.AsyncClient(base_url=args.url) as c:
        before = (await c.get("/v1/usage")).json()
        t = time.perf_counter()
        res = await fire(c, args.n, args.max_cost)
        wall = time.perf_counter() - t
        after = (await c.get("/v1/usage")).json()
    after = dict(after, spent_usd=round(after["spent_usd"] - before["spent_usd"], 6))
    return report(res, after, None, wall)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url")
    p.add_argument("--fake", action="store_true")
    p.add_argument("-n", type=int, default=30)
    p.add_argument("--max-cost", type=float, default=None)
    p.add_argument("--total-budget", type=float, default=None)
    p.add_argument("--latency-ms", type=float, default=300)
    p.add_argument("--error-rate", type=float, default=0.1)
    p.add_argument("--rate-429", type=float, default=0.05)
    p.add_argument("--fake-rpm", type=int, default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    if not (args.url or args.fake):
        p.error("give --url or --fake")
    out = asyncio.run(run_fake(args) if args.fake else run_url(args))
    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
