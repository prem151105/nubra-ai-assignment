"""Model selection: find the cheapest model-per-step combination that meets a quality bar.

Search space: analyze in {skip} + M, draft in M, verify in {skip} + M. With 7
models that is 8 x 7 x 8 = 448 combinations; running all of them on 23
scenarios (plus a judge call each) would cost ~100x the final system's daily
spend. The search:

0. **Health check** every model and the judge with a tiny request. Models that
   are down or out of quota are left out (and listed in the report) - they
   would otherwise look like "bad models" and corrupt the comparison.
1. **Baseline** (optional): one fixed premium setup (default: the most
   expensive healthy model in every step) on the full set - what we would run
   without optimisation.
2. **Screen drafters** on a small stratified subset with analyze and verify
   switched off. Drafting dominates both quality and cost.
3. **Measure helper uplift**: add the cheapest model as analyzer and as
   verifier to the two best drafters; record the quality change per helper.
4. **Prune**: optimistic quality = screened drafter quality + positive helper
   uplift + slack. Combinations below the bar even optimistically are not run.
5. **Cost-ordered confirmation**: survivors sorted by estimated cost per
   answer (token profile measured so far x configured prices). Each is run on
   the subset; if it clears the bar (minus a tolerance) it is run on the full
   set. A drafter whose combinations clearly miss the bar (by more than the
   slack) MAX_MISSES times is dropped: helpers cannot rescue it, and a cheap
   weak drafter would otherwise use up the search. The first combination that
   clears the bar on the full set with no errors is selected: the cheapest
   passing one among those not pruned or dropped.

Availability is kept apart from quality: screening uses the mean quality of
the scenarios that were answered, and a combination with more than a third of
its runs lost to provider errors is marked unavailable rather than bad. The
final pick must answer every scenario.

Money is capped twice: the cost ledger refuses any call that would cross
``--budget-usd`` (hard, per call, before spending), and before each
evaluation the projected cost is checked against what is left. The on-disk
response cache makes combinations that share a prefix reuse earlier calls.
"""
from __future__ import annotations

import csv
import logging
import time
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import yaml

from .config import LLM_STEPS, SKIP, ModelConfig, StepSelection
from .evaluation.runner import ComboResult, evaluate
from .llm.errors import BudgetExceeded, PlannerError
from .llm.limits import UsageTracker
from .runtime import Runtime

log = logging.getLogger("planner.optimize")

# Token profile per step before anything is measured: (input, output incl. reasoning).
PRIOR_TOKENS = {"analyze": (400, 400), "draft": (6500, 2500), "verify": (1200, 600), "judge": (2500, 800)}
UNAVAILABLE_SHARE = 1 / 3
MAX_MISSES = 4  # clear misses before a drafter is given up

REPORT_COLUMNS = [
    "phase", "eval_set", "model_analyze", "model_draft", "model_verify", "n_scenarios", "quality",
    "quality_answered", "availability", "accuracy", "context_recall", "citation_recall", "hallucination_rate",
    "draft_citations_dropped_rate", "cost_per_answer_usd", "est_cost_per_answer_usd", "p50_latency_ms",
    "p95_latency_ms", "errors", "meets_bar", "note", "run_spend_usd", "total_spend_usd", "wall_s",
]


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
    """k scenarios taken round-robin over the primary categories (plan / not_allowed / unsettled / amended)."""
    by_cat: dict[str, list[dict]] = {}
    for s in scenarios:
        by_cat.setdefault(s["category"][0], []).append(s)
    cats = sorted(by_cat)
    out: list[dict] = []
    i = 0
    while len(out) < min(k, len(scenarios)) and i < 10 * k:
        pool = [s for s in by_cat[cats[i % len(cats)]] if s not in out]
        if pool:
            out.append(pool[0])
        i += 1
    return out


class Optimizer:
    def __init__(self, rt: Runtime, models: dict[str, ModelConfig], scenarios: list[dict], *, min_quality: float,
                 budget_usd: float, judge: list[str], subset_size: int = 6, concurrency: int = 4,
                 tolerance: float = 0.03, slack: float = 0.05, baseline: bool | tuple[str, str, str] = True,
                 report_path: Path, selected_path: Path, max_cost_per_answer: float | None = 0.50):
        self.rt = rt
        self.all_models = models
        self.models = dict(models)  # narrowed to healthy models by the health check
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
        self.unhealthy: dict[str, str] = {}
        self.stopped_reason: str | None = None
        self.budget_skips = 0
        self._call_log: list[tuple[str, str, int, int]] = []

    # ---------------- helpers ----------------

    def _price_key(self, m: str) -> tuple:
        p = self.all_models[m].price
        return (p.input + 4 * p.output, m)  # weights output higher: answers are output-heavy

    @property
    def by_price(self) -> list[str]:
        return sorted(self.models, key=self._price_key)

    def est_cost(self, combo) -> float:
        return sum(self.profile.cost(step, self.all_models[m]) for step, m in zip(LLM_STEPS, combo) if m != SKIP)

    def est_judge_cost(self) -> float:
        return self.profile.cost("judge", self.all_models[self.judge[0]]) if self.judge else 0.0

    def remaining(self) -> float:
        return self.budget_usd - self.rt.ledger.spent - self.rt.ledger.reserved

    @staticmethod
    def selection(combo) -> dict[str, StepSelection]:
        # No fallbacks while searching: we want to measure *this* model, not whatever answered.
        return {step: StepSelection(m, []) for step, m in zip(LLM_STEPS, combo)}

    def _row(self, phase: str, eval_set: str, extra: dict) -> None:
        self.rows.append({"phase": phase, "eval_set": eval_set, **extra, "total_spend_usd": round(self.rt.ledger.spent, 6)})
        self.write_report()

    def write_report(self) -> None:
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        with self.report_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=REPORT_COLUMNS, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.rows)

    # ---------------- phases ----------------

    async def health_check(self) -> None:
        async def probe(mid: str):
            usage = UsageTracker()
            try:
                # A unique prompt so the response cache can never answer the probe.
                await self.rt.router.call(step="health", chain=[mid], system="Reply with the JSON object {\"ok\": true}.",
                                          user=f"ping {time.time_ns()}", max_tokens=200, json_mode=True, budget=None, usage=usage, max_retries=2)
                return mid, None
            except PlannerError as e:
                if e.type == "rate_limited" and "quota" not in e.message.lower():
                    # A per-minute limit is not an outage: the limiter will pace the real calls.
                    return mid, None
                return mid, f"{e.type}: {' '.join(e.message.split())[:160]}"

        import asyncio

        for mid, err in await asyncio.gather(*(probe(m) for m in self.all_models)):
            if err:
                self.unhealthy[mid] = err
                self.models.pop(mid, None)
            self._row("health", "-", {"model_draft": mid, "errors": int(bool(err)), "note": err or "ok"})
        self.judge = [j for j in self.judge if j in self.models]
        log.info("healthy models: %s; unavailable: %s", list(self.models), self.unhealthy)

    async def run_combo(self, combo, phase: str, scenarios: list[dict]) -> ComboResult | None:
        key = tuple(combo)
        eval_set = "full" if len(scenarios) == len(self.scenarios) else "subset"
        if eval_set in self.results.get(key, {}):
            return self.results[key][eval_set]
        if any(m != SKIP and m not in self.models for m in combo):
            return None
        projected = len(scenarios) * (self.est_cost(combo) + self.est_judge_cost()) * 1.3
        if projected > self.remaining():
            # Skip this one, keep searching: a cheaper combination may still fit. (Stopping here let
            # one costly model end the search before the cheap candidates were confirmed.)
            note = f"skipped: projected ${projected:.3f} exceeds remaining ${self.remaining():.3f}"
            log.info("%s %s", "/".join(combo), note)
            self.budget_skips += 1
            self._row(phase, eval_set, {"model_analyze": combo[0], "model_draft": combo[1], "model_verify": combo[2],
                                        "n_scenarios": len(scenarios), "note": note})
            return None
        spent_before, t0, n_before = self.rt.ledger.spent, time.perf_counter(), len(self._call_log)
        try:
            res = await evaluate(self.rt, scenarios, self.selection(combo), judge_chain=self.judge, concurrency=self.concurrency,
                                 max_cost_usd=self.max_cost_per_answer, strict_judge=True)
        except BudgetExceeded as e:
            self.stopped_reason = f"budget: {e.message}"
            log.warning("budget cap reached during %s: %s", combo, e.message)
            return None
        for step, model, i, o in self._call_log[n_before:]:
            self.profile.record(step, model, i, o)
        self.results.setdefault(key, {})[eval_set] = res
        unavailable = res.availability < 1 - UNAVAILABLE_SHARE
        note = ""
        if res.errors:
            first = next((r.error for r in res.runs if r.error), "")
            note = ("UNAVAILABLE: " if unavailable else "") + f"{res.errors} errors, e.g. {' '.join(first.split())[:120]}"
        self._row(phase, eval_set, {
            **res.summary(), "est_cost_per_answer_usd": round(self.est_cost(combo), 6),
            "meets_bar": res.quality >= self.min_quality and res.errors == 0, "note": note,
            "run_spend_usd": round(self.rt.ledger.spent - spent_before, 6), "wall_s": round(time.perf_counter() - t0, 1),
        })
        log.info("%-8s %-6s %-48s q=%.3f (answered %.3f, avail %.2f) acc=%.3f hal=%.3f $/ans=%.5f spent=$%.3f",
                 phase, eval_set, "/".join(combo), res.quality, res.quality_answered, res.availability, res.accuracy,
                 res.hallucination_rate, res.cost_per_answer, self.rt.ledger.spent)
        return None if unavailable else res

    # ---------------- search ----------------

    async def run(self) -> dict:
        def listen(rec) -> None:
            self._call_log.append((rec.step, rec.model, rec.input_tokens, rec.output_tokens))

        self.rt.router.listeners.append(listen)
        try:
            return await self._search()
        finally:
            self.rt.router.listeners.remove(listen)

    async def _search(self) -> dict:
        await self.health_check()
        if not self.models or not self.judge:
            self.stopped_reason = "no healthy models" if not self.models else "judge model unavailable"
            return self.finish(None)


        # Screen drafters, cheapest first.
        q0: dict[str, float] = {}
        for m in [m for m in self.by_price if self.models[m].can("draft")]:
            r = await self.run_combo((SKIP, m, SKIP), "screen", self.subset)
            if r:
                q0[m] = r.quality_answered
        if not q0:
            self.stopped_reason = self.stopped_reason or "no drafter produced answers"
            return self.finish(None)

        # Helper uplift with the cheapest healthy model as analyzer / verifier.
        helpers = [m for m in self.by_price if self.models[m].can("analyze") and self.models[m].can("verify")]
        cheapest = helpers[0] if helpers else self.by_price[0]
        top = sorted(q0, key=lambda m: -q0[m])[:2]
        d_an, d_ver = [], []
        for d in top:
            ra = await self.run_combo((cheapest, d, SKIP), "uplift", self.subset)
            rv = await self.run_combo((SKIP, d, cheapest), "uplift", self.subset)
            if ra:
                d_an.append(ra.quality_answered - q0[d])
            if rv:
                d_ver.append(rv.quality_answered - q0[d])
        up_an = max(d_an, default=0.0)
        up_ver = max(d_ver, default=0.0)
        log.info("helper uplift: analyze %+.3f, verify %+.3f", up_an, up_ver)

        # Prune with an optimistic bound, then confirm in order of estimated cost.
        M = self.by_price
        candidates = []
        A = [m for m in M if self.models[m].can("analyze")]
        V = [m for m in M if self.models[m].can("verify")]
        for a, d, v in product([SKIP, *A], [m for m in M if m in q0], [SKIP, *V]):
            ub = q0[d] + (max(up_an, 0) if a != SKIP else 0) + (max(up_ver, 0) if v != SKIP else 0) + self.slack
            if ub >= self.min_quality:
                candidates.append((a, d, v))
        candidates.sort(key=lambda c: (self.est_cost(c), c))
        total = (len(A) + 1) * (len(V) + 1) * len([m for m in M if self.models[m].can("draft")])
        log.info("%d of %d combinations survive pruning", len(candidates), total)
        self.search_stats = {"combinations_total": total, "survived_pruning": len(candidates)}

        best = None
        misses: dict[str, int] = {}
        for combo in candidates:
            if misses.get(combo[1], 0) >= MAX_MISSES:
                continue
            if self.stopped_reason and self.stopped_reason.startswith("budget"):
                break  # the ledger itself refused a call: the budget is spent
            sub = await self.run_combo(combo, "search", self.subset)
            if sub is not None and sub.quality_answered + self.slack < self.min_quality:
                misses[combo[1]] = misses.get(combo[1], 0) + 1
                if misses[combo[1]] == MAX_MISSES:
                    log.info("giving up on drafter %s after %d clear misses", combo[1], MAX_MISSES)
            if sub is None or sub.quality_answered + self.tolerance < self.min_quality:
                continue
            full = await self.run_combo(combo, "confirm", self.scenarios)
            if full is not None and full.quality >= self.min_quality and full.errors == 0:
                best = combo
                break
        # The "before optimisation" reference runs last, and only if it still fits: it is the most
        # expensive evaluation and must never crowd out the search itself.
        if self.baseline:
            base = self.baseline if isinstance(self.baseline, tuple) else (self.by_price[-1],) * 3
            self.baseline_combo = base
            await self.run_combo(base, "baseline", self.scenarios)
        return self.finish(best)

    def finish(self, best) -> dict:
        full = {k: v["full"] for k, v in self.results.items() if "full" in v}
        meets = best is not None
        if best is None and full:
            passing = [k for k in full if full[k].quality >= self.min_quality and full[k].errors == 0]
            best = (min(passing, key=lambda k: full[k].cost_per_answer) if passing
                    else max(full, key=lambda k: (full[k].errors == 0, full[k].quality)))
            meets = bool(passing)
        if best is None:
            subs = {k: v["subset"] for k, v in self.results.items() if "subset" in v}
            best = max(subs, key=lambda k: subs[k].quality_answered) if subs else (SKIP, (self.by_price or list(self.all_models))[0], SKIP)

        # Fallbacks per step: other healthy models that did well in that role, then the rest by price,
        # then models that were unavailable during the search (they may be back by the time we serve).
        role_q: dict[int, dict[str, float]] = {0: {}, 1: {}, 2: {}}
        for combo, v in self.results.items():
            if "subset" in v:
                for i, m in enumerate(combo):
                    if m != SKIP:
                        # quality counting failures as 0: a model that often fails (503s) is a poor fallback
                        role_q[i][m] = max(role_q[i].get(m, 0.0), v["subset"].quality)

        def fallbacks(i: int, primary: str) -> list[str]:
            known = sorted((m for m in role_q[i] if m != primary), key=lambda m: (-role_q[i][m], self._price_key(m)))
            role = LLM_STEPS[i]
            rest = [m for m in self.by_price if m != primary and m not in known and self.all_models[m].can(role)]
            return known + rest + [m for m in self.unhealthy if m != primary and self.all_models[m].can(role)]

        steps = {}
        for i, step in enumerate(LLM_STEPS):
            m = best[i]
            steps[step] = {"model": m} if m == SKIP else {"model": m, "fallbacks": fallbacks(i, m)}
        res_full = self.results.get(tuple(best), {}).get("full")
        base_combo = getattr(self, "baseline_combo", None)
        base = self.results.get(tuple(base_combo), {}).get("full") if base_combo else None
        doc = {
            "steps": steps,
            "meets_quality_bar": bool(meets),
            "min_quality": self.min_quality,
            "evaluation": res_full.summary() if res_full else None,
            "baseline": base.summary() if base else None,
            "search": {
                "evaluations_run": sum(1 for r in self.rows if r["phase"] not in ("health",)),
                **getattr(self, "search_stats", {}),
                "spent_usd": round(self.rt.ledger.spent, 4), "budget_usd": self.budget_usd,
                "stopped_reason": self.stopped_reason, "skipped_for_budget": self.budget_skips, "judge": self.judge[0] if self.judge else None,
                "unavailable_models": self.unhealthy,
            },
        }
        self.selected_path.parent.mkdir(parents=True, exist_ok=True)
        header = "# Written by `python -m planner optimize`. Edit by hand only to pin a model.\n"
        self.selected_path.write_text(header + yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        self.write_report()
        return doc
