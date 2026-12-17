"""Real-provider test against a running service: the brief's 3 example scenarios, then N parallel requests.

    python scripts/real_load_test.py --url http://localhost:8000 -n 25 --out reports/real_load.json

Writes every answer (the 3 examples in full) plus a summary: status codes, latency, which model drafted,
the sum of per-request costs and the server ledger's change over the same period (they must match).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx

EXAMPLES = [
    "A stockbroker wants to let its retail clients run their own Python strategies through its trading API. What must it do?",
    "A research analyst wants to sell a strategy whose logic is hidden from subscribers and that places orders for them "
    "automatically, through several brokers. How can this be done compliantly?",
    "A fintech app with no SEBI registration wants to place orders for its users through a broker's API using one shared "
    "API key. Is this possible, and if not, what is the nearest compliant setup?",
]
MIX = [
    "A broker wants to let retail clients run their own Python strategies through its API.",
    "A research analyst wants to sell a black-box algo to retail clients through several brokers.",
    "A fintech with no SEBI registration wants to use one shared API key for all its users.",
    "An algo provider wants to host black-box algos of several third-party research analysts.",
    "Can an algo strategy place market orders for retail clients?",
    "A tech-savvy client wants to share their registered algo with a friend.",
    "Do research analysts need call recordings with institutional clients?",
    "An algo provider without ISO 27001 certification wants empanelment.",
    "A broker wants to host its API server outside India.",
    "A retail client used an LLM to write their strategy code; are they tech-savvy?",
]


async def one(client: httpx.AsyncClient, url: str, scenario: str) -> dict:
    t = time.perf_counter()
    try:
        r = await client.post(f"{url}/v1/plan", json={"scenario": scenario}, timeout=900)
        body = r.json()
    except Exception as e:  # noqa: BLE001
        return {"scenario": scenario, "status": -1, "error": repr(e)[:160], "s": round(time.perf_counter() - t, 1)}
    out = {"scenario": scenario, "status": r.status_code, "s": round(time.perf_counter() - t, 1),
           "request_id": r.headers.get("x-request-id"), "usage": body.get("usage")}
    if r.status_code == 200:
        out["models"] = body["usage"]["models"]
        out["claims"] = len(body["plan"]) + len(body["not_allowed"])
        out["answer"] = {k: body[k] for k in ("plan", "not_allowed", "open_questions")}
    else:
        out["error"] = body.get("error")
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("-n", type=int, default=25)
    ap.add_argument("--out", default="reports/real_load.json")
    a = ap.parse_args()
    out = Path(a.out)
    async with httpx.AsyncClient() as c:
        u0 = (await c.get(f"{a.url}/v1/usage")).json()
        t0 = time.perf_counter()
        examples = await asyncio.gather(*[one(c, a.url, s) for s in EXAMPLES])
        u1 = (await c.get(f"{a.url}/v1/usage")).json()
        out.write_text(json.dumps({"examples": examples}, indent=1, ensure_ascii=False), encoding="utf-8")
        t1 = time.perf_counter()
        load = await asyncio.gather(*[one(c, a.url, MIX[i % len(MIX)]) for i in range(a.n)])
        u2 = (await c.get(f"{a.url}/v1/usage")).json()
        models = (await c.get(f"{a.url}/v1/models")).json()["steps"]

    def summary(runs, ua, ub, wall):
        ok = [r for r in runs if r["status"] == 200]
        drafted = {}
        for r in ok:
            m = next((x["model"] for x in r["models"] if x["step"] == "draft"), "?")
            drafted[m] = drafted.get(m, 0) + 1
        return {
            "requests": len(runs), "answered": len(ok),
            "status_codes": {str(k): sum(1 for r in runs if r["status"] == k) for k in sorted({r["status"] for r in runs})},
            "wall_s": round(wall, 1), "p50_s": statistics.median(r["s"] for r in runs), "max_s": max(r["s"] for r in runs),
            "drafted_by": drafted, "min_claims": min((r["claims"] for r in ok), default=None),
            "sum_of_request_costs_usd": round(sum((r.get("usage") or {}).get("cost_usd", 0) for r in runs), 6),
            "ledger_spent_usd": round(ub["spent_usd"] - ua["spent_usd"], 6), "ledger_reserved_after": ub["reserved_usd"],
            "errors": [r.get("error") for r in runs if r["status"] != 200],
        }

    report = {
        "chain_per_step": models,
        "examples_summary": summary(examples, u0, u1, t1 - t0),
        "load_summary": summary(load, u1, u2, time.perf_counter() - t1),
        "examples": examples,
        "load": [{k: v for k, v in r.items() if k != "answer"} for r in load],
    }
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("chain_per_step", "examples_summary", "load_summary")}, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
