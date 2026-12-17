"""Retrieval recall without any LLM: the share of eval key points whose annotated source page is
among the retrieved chunks, using only the scenario text as the query.

    python scripts/measure_retrieval.py [--csv reports/retrieval_recall.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from planner.config import load_pipeline_settings  # noqa: E402
from planner.corpus import Corpus  # noqa: E402
from planner.evaluation.scorer import key_point_sources  # noqa: E402
from planner.retrieval import Retriever, load_query_expansion, retrieve, scenario_queries  # noqa: E402

SIZES = (14, 20, 24, 28)


EXPANSION = [] if "--no-expansion" in sys.argv else load_query_expansion()
EXTRA = int(__import__("planner.config", fromlist=["x"]).load_pipeline_settings()["retrieval"].get("expansion_chunks", 0))


def queries(scenario: str) -> list[str]:
    return scenario_queries(scenario)


def recall(corpus, retriever, scenarios, k, size) -> tuple[float, int, float]:
    hit = tot = chunks = 0
    for s in scenarios:
        # Same retrieval as the service: scenario queries, then up to 8 topic chunks on top.
        hits = retrieve(retriever, s["scenario"], queries(s["scenario"]), EXPANSION, k, size, EXTRA)
        chunks += len(hits)
        pages = {(h.chunk.document[:2], h.chunk.page) for h in hits}
        for kp in s["key_points"]:
            src = key_point_sources(kp.get("source", ""))
            if src:
                tot += 1
                hit += any((d, p) in pages for d, a, b in src for p in range(a, b + 1))
    return hit / tot, tot, chunks / len(scenarios)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--eval-dir", default=str(ROOT / "eval"))
    ap.add_argument("--no-expansion", action="store_true", help="scenario text only (the old behaviour)")
    args = ap.parse_args()
    corpus = Corpus()
    r = load_pipeline_settings()["retrieval"]
    k, sw, gw = r["top_k_per_query"], r["superseded_weight"], r["guidance_weight"]
    rows = []
    for name, dense in (("bm25", False), ("hybrid", True)):
        ret = Retriever(corpus, sw, gw, dense=dense)
        if dense and ret.dense is None:
            print("hybrid: no embeddings, skipped")
            continue
        for label in ("scenarios", "heldout"):
            sc = [json.loads(x) for x in (Path(args.eval_dir) / f"{label}.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
            row = {"method": name, "set": label}
            for size in SIZES:
                v, n, avg = recall(corpus, ret, sc, k, size)
                row |= {"key_points": n, f"max_{size}": round(v, 3), f"avg_chunks_{size}": round(avg, 1)}
            rows.append(row)
            print(row)
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
