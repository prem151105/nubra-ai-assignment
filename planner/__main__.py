"""Command line entry point.

    python -m planner ingest
    python -m planner serve [--host 0.0.0.0 --port 8000]
    python -m planner optimize --eval eval/scenarios.jsonl --min-quality 0.8 --budget-usd 5
    python -m planner eval --eval eval/scenarios.jsonl [--judge MODEL_ID]
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import logging
import sys
from pathlib import Path

from .config import ROOT, SKIP, StepSelection, load_models, load_selection


def _judge_chain(models, judge: str | None, budget: float = 5.0) -> list[str]:
    if judge == "none":
        return []
    by_price = sorted([m for m in models if models[m].can("judge")], key=lambda m: -(models[m].price.input + 4 * models[m].price.output))
    if judge:
        if judge not in models:
            sys.exit(f"--judge {judge!r} is not in config/models.yaml")
        # One strong fallback only: grading with a much weaker model would make scores inconsistent.
        return [judge, *[m for m in by_price if m != judge][:1]]
    # Default judge: the strongest (most expensive) model the budget can afford for a whole search,
    # judging roughly 120 answers; a $75/M-token model would otherwise eat the $5 before the search ends.
    affordable = [m for m in by_price if 120 * models[m].price.cost(2500, 800) <= 0.4 * budget]
    return (affordable or by_price[::-1])[:2]


def cmd_ingest(args) -> None:
    from .config import index_path
    from .corpus import Corpus, build_index

    info = build_index()
    try:
        from .embeddings import build_vectors

        info["embeddings"] = str(build_vectors(Corpus().chunks, index_path()))
    except ImportError:
        info["embeddings"] = "skipped (pip install fastembed for hybrid retrieval)"
    print(json.dumps(info, indent=2))


def cmd_serve(args) -> None:
    import uvicorn

    uvicorn.run("planner.server:app", host=args.host, port=args.port, workers=1)


def cmd_optimize(args) -> None:
    from .evaluation.scorer import load_scenarios
    from .optimize import Optimizer
    from .runtime import build_runtime

    import os

    os.environ["PLANNER_MAX_RETRIES"] = str(args.retries)  # provider 503 spikes are transient; be patient while measuring
    models = load_models()
    scenarios = load_scenarios(args.eval)
    baseline: bool | tuple = True
    if args.baseline == "none":
        baseline = False
    elif args.baseline:
        parts = tuple(x.strip() for x in args.baseline.split(","))
        if len(parts) == 1:
            parts = parts * 3
        if len(parts) != 3 or any(p != SKIP and p not in models for p in parts):
            sys.exit("--baseline takes MODEL or ANALYZE,DRAFT,VERIFY with configured model ids (or 'none')")
        baseline = parts
    rt = build_runtime(use_cache=not args.no_cache, total_budget=args.budget_usd)
    # One judge only: every score in a comparison must come from the same grader.
    judge = _judge_chain(models, args.judge, args.budget_usd)[:1]
    opt = Optimizer(
        rt, models, scenarios, min_quality=args.min_quality, budget_usd=args.budget_usd,
        judge=judge, subset_size=args.subset, concurrency=args.concurrency,
        baseline=baseline, report_path=Path(args.report), selected_path=Path(args.out),
    )

    async def go():
        try:
            return await opt.run()
        finally:
            await rt.aclose()

    doc = asyncio.run(go())
    print(json.dumps(doc, indent=2))
    print(f"\nwrote {args.out} and {args.report}; spent ${rt.ledger.spent:.4f} of ${args.budget_usd}")
    sys.exit(0 if doc["meets_quality_bar"] else 2)


def cmd_eval(args) -> None:
    from .evaluation.runner import evaluate
    from .evaluation.scorer import load_scenarios
    from .runtime import build_runtime

    models = load_models()
    sel = load_selection(models)
    for override in args.set or []:
        step, _, model = override.partition("=")
        if step not in sel or (model != SKIP and model not in models):
            sys.exit(f"bad --set {override!r}; use step=model_id with a configured model or 'skip'")
        sel[step] = StepSelection(model, [] if args.no_fallback else sel[step].fallbacks)
    if args.no_fallback:
        sel = {k: StepSelection(v.model, []) for k, v in sel.items()}
    scenarios = load_scenarios(args.eval)
    if args.only:
        scenarios = [s for s in scenarios if s["id"] in set(args.only.split(","))]
    rt = build_runtime(use_cache=not args.no_cache, total_budget=args.budget_usd)

    async def go():
        try:
            return await evaluate(rt, scenarios, sel, judge_chain=_judge_chain(models, args.judge),
                                  concurrency=args.concurrency, max_cost_usd=args.max_cost)
        finally:
            await rt.aclose()

    res = asyncio.run(go())
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in res.runs:
        s = r.score
        rows.append({
            "id": r.id, "ok": r.ok, "error": " ".join((r.error or "").split())[:200],
            "quality": round(s.quality, 4) if s else 0, "accuracy": round(s.accuracy, 4) if s else 0,
            "citation_recall": round(s.citation_recall, 4) if s else 0,
            "hallucination_rate": round(s.hallucination_rate, 4) if s else 1,
            "claims": s.n_claims if s else 0, "cost_usd": round(r.cost_usd, 6), "latency_ms": round(r.latency_ms),
            "judged_by": s.judged_by if s else "", "missed_key_points": " | ".join(s.missed_key_points) if s else "",
            "unsupported_claims": " | ".join(s.unsupported_claims) if s else "",
        })
    with (out / "eval.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "eval_answers.json").write_text(json.dumps(
        [{"id": r.id, "answer": r.answer, "fallbacks": r.fallbacks, "retrieved": r.retrieved} for r in res.runs], indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {"selection": {k: v.chain for k, v in sel.items()}, **res.summary(), "spent_usd": round(rt.ledger.spent, 4)}
    (out / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(prog="planner")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ingest", help="build data/index from data/documents").set_defaults(fn=cmd_ingest)

    s = sub.add_parser("serve", help="run the HTTP API")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)

    o = sub.add_parser("optimize", help="choose the cheapest model per step that meets the quality bar")
    o.add_argument("--eval", default=str(ROOT / "eval" / "scenarios.jsonl"))
    o.add_argument("--min-quality", type=float, default=0.8)
    o.add_argument("--budget-usd", type=float, default=5.0, help="hard cap on money the search may spend")
    o.add_argument("--judge", default=None, help="model id used to grade answers (default: most expensive configured)")
    o.add_argument("--subset", type=int, default=6, help="screening subset size")
    o.add_argument("--concurrency", type=int, default=4)
    o.add_argument("--baseline", default=None, help="MODEL or ANALYZE,DRAFT,VERIFY run on the full set as the "
                   "'before optimisation' reference (default: most expensive healthy model everywhere; 'none' to skip)")
    o.add_argument("--retries", type=int, default=5, help="attempts per model call while measuring")
    o.add_argument("--no-cache", action="store_true")
    o.add_argument("--out", default=str(ROOT / "config" / "selected.yaml"))
    o.add_argument("--report", default=str(ROOT / "reports" / "optimize.csv"))
    o.set_defaults(fn=cmd_optimize)

    e = sub.add_parser("eval", help="evaluate the current selection on the scenario set")
    e.add_argument("--eval", default=str(ROOT / "eval" / "scenarios.jsonl"))
    e.add_argument("--judge", default=None, help="model id, or 'none' for the offline keyword scorer")
    e.add_argument("--set", action="append", help="override a step, e.g. --set draft=flash-3.6 (repeatable)")
    e.add_argument("--no-fallback", action="store_true")
    e.add_argument("--only", help="comma-separated scenario ids")
    e.add_argument("--concurrency", type=int, default=6)
    e.add_argument("--max-cost", type=float, default=0.25, help="per-answer cap")
    e.add_argument("--budget-usd", type=float, default=5.0)
    e.add_argument("--no-cache", action="store_true")
    e.add_argument("--out-dir", default=str(ROOT / "reports"))
    e.set_defaults(fn=cmd_eval)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
