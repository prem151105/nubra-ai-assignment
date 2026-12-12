"""Run the pipeline over eval scenarios and aggregate metrics."""
from __future__ import annotations

import asyncio
import statistics
from dataclasses import asdict, dataclass, field

from ..config import StepSelection
from ..llm.errors import BudgetExceeded, PlannerError
from ..runtime import Runtime
from .scorer import ScoreResult, context_recall, score_answer


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    k = (len(v) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


@dataclass
class ScenarioRun:
    id: str
    ok: bool
    error: str | None
    cost_usd: float  # nominal cost of the answer at list price (cache hits included)
    billed_usd: float  # money actually spent in this run
    latency_ms: float  # sum of model-call latencies (as first measured) + local work
    score: ScoreResult | None
    draft_unverifiable: int = 0  # citations the deterministic checker had to drop
    citations_total: int = 0
    answer: dict | None = None
    fallbacks: list[str] = field(default_factory=list)
    context_recall: float | None = None  # retrieval only: key-point source pages given to the drafter
    escalated: str = ""
    retrieved: list[str] = field(default_factory=list)


@dataclass
class ComboResult:
    selection: dict[str, str]
    runs: list[ScenarioRun]

    @property
    def n(self) -> int:
        return len(self.runs)

    def _mean(self, f) -> float:
        vals = [f(r) for r in self.runs]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def quality(self) -> float:
        return self._mean(lambda r: r.score.quality if r.score else 0.0)

    @property
    def quality_answered(self) -> float:
        """Mean quality over scenarios that got an answer (provider outages excluded)."""
        ok = [r.score.quality for r in self.runs if r.score]
        return sum(ok) / len(ok) if ok else 0.0

    @property
    def context_recall(self) -> float:
        vals = [r.context_recall for r in self.runs if r.context_recall is not None]
        return sum(vals) / len(vals) if vals else 0.0

    @property
    def availability(self) -> float:
        return sum(1 for r in self.runs if r.ok and r.score) / len(self.runs) if self.runs else 0.0

    @property
    def accuracy(self) -> float:
        return self._mean(lambda r: r.score.accuracy if r.score else 0.0)

    @property
    def citation_recall(self) -> float:
        return self._mean(lambda r: r.score.citation_recall if r.score else 0.0)

    @property
    def hallucination_rate(self) -> float:
        claims = sum(r.score.n_claims for r in self.runs if r.score)
        bad = sum(len(r.score.unsupported_claims) for r in self.runs if r.score)
        failed = sum(1 for r in self.runs if not r.ok)
        # Failed scenarios count as fully hallucinated answers (1 pseudo-claim each), so errors cannot look good.
        return (bad + failed) / (claims + failed) if (claims + failed) else 0.0

    @property
    def cost_per_answer(self) -> float:
        ok = [r.cost_usd for r in self.runs if r.ok]
        return sum(ok) / len(ok) if ok else 0.0

    @property
    def billed(self) -> float:
        return sum(r.billed_usd for r in self.runs) + sum(r.score.judge_cost for r in self.runs if r.score)

    @property
    def p50(self) -> float:
        return pct([r.latency_ms for r in self.runs if r.ok], 0.5)

    @property
    def p95(self) -> float:
        return pct([r.latency_ms for r in self.runs if r.ok], 0.95)

    @property
    def errors(self) -> int:
        return sum(1 for r in self.runs if not r.ok)

    @property
    def draft_unverifiable_rate(self) -> float:
        tot = sum(r.citations_total for r in self.runs)
        return sum(r.draft_unverifiable for r in self.runs) / tot if tot else 0.0

    def summary(self) -> dict:
        return {
            **{f"model_{k}": v for k, v in self.selection.items()},
            "n_scenarios": self.n,
            "quality": round(self.quality, 4),
            "quality_answered": round(self.quality_answered, 4),
            "context_recall": round(self.context_recall, 4),
            "availability": round(self.availability, 4),
            "accuracy": round(self.accuracy, 4),
            "citation_recall": round(self.citation_recall, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "draft_citations_dropped_rate": round(self.draft_unverifiable_rate, 4),
            "cost_per_answer_usd": round(self.cost_per_answer, 6),
            "p50_latency_ms": round(self.p50),
            "p95_latency_ms": round(self.p95),
            "errors": self.errors,
        }


async def run_scenario(rt: Runtime, scenario: dict, selection: dict[str, StepSelection], judge_chain: list[str] | None,
                       max_cost_usd: float | None, strict_judge: bool = False) -> ScenarioRun:
    try:
        res = await rt.pipeline.run(scenario["scenario"], max_cost_usd=max_cost_usd, selection=selection)
    except BudgetExceeded:
        raise
    except PlannerError as e:
        return ScenarioRun(scenario["id"], False, f"{e.type}: {e.message}", 0.0, 0.0, 0.0, None)
    calls = res.usage.calls
    live_ms = sum(c.latency_ms for c in calls if not c.cached)
    model_ms = sum(c.latency_ms for c in calls)
    latency = model_ms + max(0.0, res.latency_ms - live_ms)  # cached calls count at their original latency
    try:
        score = await score_answer(rt.corpus, scenario, res.answer, router=rt.router if judge_chain else None, judge_chain=judge_chain)
    except BudgetExceeded:
        raise
    except PlannerError as e:
        if strict_judge:
            # The optimizer compares combinations, so every score must come from the same judge.
            return ScenarioRun(scenario["id"], False, f"judge {e.type}: {e.message}", res.usage.cost, res.usage.billed,
                               latency, None, answer=res.answer)
        # Plain eval: fall back to the offline keyword scorer rather than losing the data point.
        score = await score_answer(rt.corpus, scenario, res.answer)
        score.judged_by = f"keywords (judge failed: {e.type})"
    return ScenarioRun(
        scenario["id"], True, None, res.usage.cost, res.usage.billed, latency, score,
        draft_unverifiable=res.report.citations_dropped, citations_total=res.report.citations_total,
        answer=res.answer, fallbacks=[e for e in res.usage.errors if "failed" in e],
        context_recall=context_recall(rt.corpus, scenario, res.retrieved), escalated=res.report.escalated,
        retrieved=res.retrieved,
    )


async def evaluate(rt: Runtime, scenarios: list[dict], selection: dict[str, StepSelection], *, judge_chain: list[str] | None,
                   concurrency: int = 6, max_cost_usd: float | None = None, strict_judge: bool = False) -> ComboResult:
    sem = asyncio.Semaphore(concurrency)

    async def one(s):
        async with sem:
            return await run_scenario(rt, s, selection, judge_chain, max_cost_usd, strict_judge)

    runs = await asyncio.gather(*(one(s) for s in scenarios))
    return ComboResult({k: v.model for k, v in selection.items()}, list(runs))


def run_to_dict(r: ScenarioRun) -> dict:
    d = asdict(r)
    return d
