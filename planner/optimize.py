"""Model selection: find the cheapest model-per-step combination that meets a quality bar.

Search space: analyze in {skip} + M, draft in M, verify in {skip} + M. With 5
models that is 6 x 5 x 6 = 180 combinations; evaluating all of them on 23
scenarios would cost ~100x more than the final answer is worth. The search:

1. **Baseline** (optional): the "use the strongest model everywhere" setup on
   the full set - the cost/quality we would have without optimisation.
2. **Screen drafters** on a small stratified subset with analyze and verify
   switched off. Drafting dominates both quality and cost.
3. **Measure helper uplift**: add the cheapest model as analyzer / verifier to
   the best drafters; record the quality gain of each helper step.
4. **Prune**: a combination's optimistic quality = screened drafter quality +
   positive helper uplifts + slack. Combinations whose optimistic quality is
   below the bar are never run.
5. **Cost-ordered confirmation**: remaining combinations sorted by estimated
   cost per answer (token profile measured so far x configured prices). Each is
   run on the subset; if it clears the bar (minus a small tolerance) it is run
   on the full set. The first one that clears the bar on the full set is the
   cheapest passing combination, so the search stops.

Money is capped twice: the cost ledger refuses any call that would cross
``--budget-usd`` (hard cap, enforced per call), and before each evaluation the
search projects its cost and skips it if it would not fit. An on-disk response
cache means combinations that share a prefix (same analyze model -> same
retrieved context -> same draft prompt) reuse earlier answers for free.
"""
from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import yaml

from .config import LLM_STEPS, SKIP, ModelConfig, StepSelection
from .evaluation.runner import ComboResult, evaluate
from .llm.errors import BudgetExceeded
from .runtime import Runtime

log = logging.getLogger("planner.optimize")

# Default token profile per step used before we have measurements (input, output incl. reasoning).
PRIOR_TOKENS = {"analyze": (400, 400), "draft": (7000, 2500), "verify": (1200, 600), "judge": (2500, 700)}


@dataclass
class TokenProfile:
    obs: dict[tuple[str, str], list[tuple[int, int]]] = field(default_factory=dict)

    def record(self, step: str, model: str, inp: int, out: int) -> None:
        self.obs.setdefault((step, model), []).append((inp, out))

    def tokens(self, step: str, model: str) -> tuple[float, float]:
        mine = self.obs.get((step, model))
        if mine:
            return (sum(i for i, _ in mine) / len(mine), sum(o for _, o in mine) / len(mine))
        other = [x for (s, _), v in self.obs.items() if s == step for x in v]
        if other:
            return (sum(i for i, _ in other) / len(other), sum(o for _, o in other) / len(other))
        return PRIOR_TOKENS[step]

    def cost(self, step: str, cfg: ModelConfig) -> float:
        i, o = self.tokens(step, cfg.id)
        return cfg.price.cost(int(i), int(o))


def stratified_subset(scenarios: list[dict], k: int) -> list[dict]:
    """Pick k scenarios covering every category (plan / not_allowed / unsettled / amended) round-robin."""
    by_cat: dict[str, list[dict]] = {}
    for s in scenarios:
        by_cat.setdefault(s["category"][0], []).append(s)
    out, i = [], 0
    cats = sorted(by_cat)
    while len(out) < min(k, len(scenarios)):
        c = cats[i % len(cats)]
        pool = [s for s in by_cat[c] if s not in out]
        if pool:
            out.append(pool[0])
        i += 1
        if i > 10 * k:
            break
    return out


class Optimizer:
    def __init__(self, rt: Runtime, models: dict[str, ModelConfig], scenarios: list[dict], *, min_quality: float,
                 budget_usd: float, judge: list[str], subset_size: int = 6, concurrency: int = 6,
                 tolerance: float = 0.03, slack: float = 0.03, baseline: bool = True, report_path: Path,
                 selected_path: Path, max_cost_per_answer: float | None = 0.25):
        self.rt = rt
        self.models = models
        self.scenarios = scenarios
        self.min_quality = min_quality
        self.budget_usd = budget_usd
        self.judge = judge
        self.subset = stratified_subset(scenarios, subset_size)
        self.concurrency = concurrency
        self.tolerance = tolerance
        self.slack = slack
        self.baseline = baseline
        self.report_path = report_path
        self.selected_path = selected_path
        self.max_cost_per_answer = max_cost_per_answer
        self.profile = TokenProfile()
        self.rows: list[dict] = []
        self.results: dict[tuple, dict[str, ComboResult]] = {}
        self.by_price = sorted(models, key=lambda m: (models[m].price.input + 4 * models[m].price.output, m))
        self.cheapest = self.by_price[0]
        self.strongest = self.by_price[-1]
        self.stopped_reason: str | None = None

    # ---------------- helpers ----------------

    def est_cost(self, combo: tuple[str, str, str]) -> float:
        total = 0.0
        for step, m in zip(LLM_STEPS, combo):
            if m != SKIP:
                total += self.profile.cost(step, self.models[m])
        return total

    def est_judge_cost(self) -> float:
        return self.profile.cost("judge", self.models[self.judge[0]])

    def remaining(self) -> float:
        return self.budget_usd - self.rt.ledger.spent - self.rt.ledger.reserved

    def selection(self, combo) -> dict[str, StepSelection]:
        sel = {}
        for step, m in zip(LLM_STEPS, combo):
            # During the search there are no fallbacks: we want to measure *this* model.
            sel[step] = StepSelection(m, [])
        return sel

    async def run_combo(self, combo, phase: str, scenarios: list[dict]) -> ComboResult | None:
        key = tuple(combo)
        done = self.results.get(key, {})
        name = "full" if len(scenarios) == len(self.scenarios) else "subset"
        if name in done:
            return done[name]
        projected = len(scenarios) * (self.est_cost(combo) + self.est_judge_cost()) * 1.3
        if projected > self.remaining():
            log.info("skip %s (%s): projected $%.3f > remaining $%.3f", combo, phase, projected, self.remaining())
            self.stopped_reason = f"budget: projected ${projected:.3f} for {combo} exceeds remaining ${self.remaining():.3f}"
            return None
        spent_before = self.rt.ledger.spent
        t0 = time.perf_counter()
        n_calls_before = len(self._call_log)
        try:
            res = await evaluate(self.rt, scenarios, self.selection(combo), judge_chain=self.judge,
                                 concurrency=self.concurrency, max_cost_usd=self.max_cost_per_answer)
        except BudgetExceeded as e:
            self.stopped_reason = f"budget: {e.message}"
            log.warning("budget cap reached during %s: %s", combo, e.message)
            return None
        for step, model, i, o in self._call_log[n_calls_before:]:
            self.profile.record(step, model, i, o)
        self.results.setdefault(key, {})[name] = res
        row = {"phase": phase, "eval_set": name, **res.summary(), "est_cost_per_answer_usd": round(self.est_cost(combo), 6),
               "meets_bar": res.quality >= self.min_quality, "run_spend_usd": round(self.rt.ledger.spent - spent_before, 6),
               "total_spend_usd": round(self.rt.ledger.spent, 6), "wall_s": round(time.perf_counter() - t0, 1)}
        self.rows.append(row)
        self.write_report()
        log.info("%-9s %-6s %-40s q=%.3f acc=%.3f hal=%.3f $/ans=%.4f spent=$%.3f", phase, name, "/".join(combo),
                 res.quality, res.accuracy, res.hallucination_rate, res.cost_per_answer, self.rt.ledger.spent)
        return res

    def write_report(self) -> None:
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        cols = ["phase", "eval_set", "model_analyze", "model_draft", "model_verify", "n_scenarios", "quality", "accuracy",
                "citation_recall", "hallucination_rate", "draft_citations_dropped_rate", "cost_per_answer_usd",
                "est_cost_per_answer_usd", "p50_latency_ms", "p95_latency_ms", "errors", "meets_bar", "run_spend_usd",
                "total_spend_usd", "wall_s"]
        with self.report_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)

    # ---------------- search ----------------

    async def run(self) -> dict:
        # Learn the real token profile (step, model) -> tokens from every call the router makes.
        self._call_log: list[tuple[str, str, int, int]] = []

        def listen(rec) -> None:
            self._call_log.append((rec.step, rec.model, rec.input_tokens, rec.output_tokens))

        self.rt.router.listeners.append(listen)
        try:
            return await self._search()
        finally:
            self.rt.router.listeners.remove(listen)

    async def _search(self) -> dict:
        M = list(self.models)
        baseline_combo = (self.strongest, self.strongest, self.strongest)

        # 1. baseline: strongest everywhere, full set
        if self.baseline:
            await self.run_combo(baseline_combo, "baseline", self.scenarios)

        # 2. screen drafters (no helpers) on the subset, cheapest first
        q0: dict[str, float] = {}
        for m in self.by_price:
            r = await self.run_combo((SKIP, m, SKIP), "screen", self.subset)
            if r:
                q0[m] = r.quality
        if not q0:
            return self.finish(None)

        # 3. helper uplift with the cheapest model as analyzer / verifier, on the two best drafters
        top = sorted(q0, key=lambda m: -q0[m])[:2]
        d_an, d_ver = [], []
        for d in top:
            ra = await self.run_combo((self.cheapest, d, SKIP), "uplift", self.subset)
            rv = await self.run_combo((SKIP, d, self.cheapest), "uplift", self.subset)
            if ra:
                d_an.append(ra.quality - q0[d])
            if rv:
                d_ver.append(rv.quality - q0[d])
        up_an = max(d_an) if d_an else 0.0
        up_ver = max(d_ver) if d_ver else 0.0
        log.info("helper uplift: analyze %+.3f, verify %+.3f", up_an, up_ver)

        # 4. prune + 5. cost-ordered confirmation
        candidates = []
        for a, d, v in product([SKIP, *M], [m for m in M if m in q0], [SKIP, *M]):
            ub = q0[d] + (max(up_an, 0) if a != SKIP else 0) + (max(up_ver, 0) if v != SKIP else 0) + self.slack
            if ub >= self.min_quality:
                candidates.append((a, d, v))
        # Helpers stronger than the cheapest model only matter if they are what makes the bar; keep them,
        # but sorting by cost means they are reached only if cheaper ones fail.
        candidates.sort(key=lambda c: (self.est_cost(c), c))
        log.info("%d of %d combinations survive pruning", len(candidates), (len(M) + 1) ** 2 * len(M))
        best = None
        tried = 0
        for combo in candidates:
            sub = self.results.get(tuple(combo), {}).get("subset") or await self.run_combo(combo, "search", self.subset)
            if sub is None:
                if self.stopped_reason and self.stopped_reason.startswith("budget"):
                    break
                continue
            tried += 1
            if sub.quality + self.tolerance < self.min_quality:
                continue
            full = await self.run_combo(combo, "confirm", self.scenarios)
            if full is None:
                break
            if full.quality >= self.min_quality and full.errors == 0:
                best = combo
                break
        return self.finish(best)

    def finish(self, best) -> dict:
        full = {k: v["full"] for k, v in self.results.items() if "full" in v}
        meets = best is not None
        if best is None and full:
            best = max(full, key=lambda k: full[k].quality)
        if best is None:
            subs = {k: v["subset"] for k, v in self.results.items() if "subset" in v}
            best = max(subs, key=lambda k: subs[k].quality) if subs else (self.cheapest, self.cheapest, self.cheapest)

        # Fallbacks: for each step, other models ordered by how well they did in that role, then by price.
        sub_q = {k: v.get("subset").quality for k, v in self.results.items() if v.get("subset")}

        def fallbacks(step_idx: int, primary: str) -> list[str]:
            scored = {}
            for combo, q in sub_q.items():
                m = combo[step_idx]
                if m not in (SKIP, primary):
                    scored[m] = max(scored.get(m, 0.0), q)
            rest = [m for m in self.by_price if m != primary and m not in scored]
            good = sorted(scored, key=lambda m: (-(scored[m] >= self.min_quality - self.tolerance), self.est_cost_one(step_idx, m)))
            return good + rest

        steps = {}
        for i, step in enumerate(LLM_STEPS):
            m = best[i]
            steps[step] = {"model": m} if m == SKIP else {"model": m, "fallbacks": fallbacks(i, m)}
        res_full = self.results.get(tuple(best), {}).get("full")
        base = self.results.get((self.strongest,) * 3, {}).get("full")
        doc = {
            "steps": steps,
            "meets_quality_bar": bool(meets),
            "min_quality": self.min_quality,
            "evaluation": res_full.summary() if res_full else None,
            "baseline_strongest_everywhere": base.summary() if base else None,
            "search": {"combinations_evaluated": len(self.rows), "spent_usd": round(self.rt.ledger.spent, 4),
                       "budget_usd": self.budget_usd, "stopped_reason": self.stopped_reason,
                       "judge": self.judge[0]},
        }
        self.selected_path.parent.mkdir(parents=True, exist_ok=True)
        header = "# Written by `python -m planner optimize`. Edit by hand only to pin a model.\n"
        self.selected_path.write_text(header + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        self.write_report()
        return doc

    def est_cost_one(self, step_idx: int, model: str) -> float:
        return self.profile.cost(LLM_STEPS[step_idx], self.models[model])


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
