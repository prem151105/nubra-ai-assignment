"""The Compliance Planner pipeline.

    analyze (LLM, optional) -> retrieve (BM25) -> draft (LLM) -> check quotes (code) -> verify (LLM, optional)

Each LLM step has its own model chain from config/selected.yaml (or an override
passed by the optimizer), so a cheap model can do query planning while a
stronger one drafts.
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

from .config import SKIP, ModelConfig, StepSelection, load_pipeline_settings
from .corpus import Corpus
from .llm.errors import BudgetExceeded, InvalidRequest, PlannerError
from .llm.limits import RequestBudget, UsageTracker
from .llm.router import Router
from .prompts import ANALYZE_SYSTEM, DRAFT_SYSTEM, VERIFY_SYSTEM
from .retrieval import Hit, Retriever, load_query_expansion, retrieve, scenario_queries
from .verify import VerificationReport, check_quote


def parse_json(text: str) -> dict[str, Any]:
    """Parse a model's JSON answer, tolerating code fences and leading prose."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        v = json.loads(t)
    except json.JSONDecodeError:
        start, end = t.find("{"), t.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no JSON object in model output")
        try:
            v = json.loads(t[start : end + 1])
        except json.JSONDecodeError as e:
            raise ValueError(f"invalid JSON: {e}") from e
    if not isinstance(v, dict):
        raise ValueError("model output is not a JSON object")
    return v


def _validate_draft(text: str) -> None:
    d = parse_json(text)
    if not any(k in d for k in ("plan", "not_allowed", "open_questions")):
        raise ValueError("draft JSON has none of plan/not_allowed/open_questions")


@dataclass
class PipelineResult:
    answer: dict[str, Any]
    usage: UsageTracker
    latency_ms: float
    models: list[dict[str, str]]
    report: VerificationReport
    draft_raw: dict[str, Any] | None = None  # before verification, for evaluation
    retrieved: list[str] = field(default_factory=list)


def order_for_context(hits: list[Hit]) -> list[Hit]:
    """Order excerpts for the drafter.

    Excerpts are grouped by document (pages in order inside a group) so related
    rules read together, and groups are ranked by their best retrieval score.
    Models use information at the start and end of a long context best and
    miss the middle ("Lost in the Middle", Liu et al., TACL 2024), so the best
    group goes first, the second best last, and the weakest in the middle.
    """
    groups: dict[str, list[Hit]] = {}
    for h in hits:
        groups.setdefault(h.chunk.document, []).append(h)
    ranked = sorted(groups.values(), key=lambda g: -max(h.score for h in g))
    front, back = ranked[0::2], ranked[1::2][::-1]
    return [h for g in front + back for h in sorted(g, key=lambda h: (h.chunk.page, h.chunk.id))]


_LABEL = re.compile(r"\[?\b(C\d{1,3})\b\]?")


def _replace_labels(answer: dict, refmap: dict) -> dict:
    """Models sometimes write the excerpt labels ("C16") into the text. The user cannot look those up:
    replace each with the document and page it stands for, and drop labels that match nothing."""
    def sub(text: str) -> str:
        def one(m: re.Match) -> str:
            c = refmap.get(m.group(1).upper())
            return f"({c.document}, p.{c.page})" if c else ""
        return re.sub(r"\s{2,}", " ", _LABEL.sub(one, text)).strip()

    for kind, fields in (("plan", ("step", "why")), ("not_allowed", ("what", "alternative")),
                         ("open_questions", ("question", "why_unclear"))):
        for item in answer[kind]:
            for f in fields:
                if isinstance(item.get(f), str):
                    item[f] = sub(item[f])
    return answer


class Pipeline:
    def __init__(self, corpus: Corpus, router: Router, models: dict[str, ModelConfig], selection: dict[str, StepSelection], settings: dict | None = None):
        self.corpus = corpus
        self.router = router
        self.models = models
        self.selection = selection
        self.settings = settings or load_pipeline_settings()
        r = self.settings["retrieval"]
        self.retriever = Retriever(corpus, r["superseded_weight"], r["guidance_weight"])
        self.expansion = load_query_expansion()

    # ---------------- steps ----------------

    async def _analyze(self, scenario: str, sel: StepSelection, budget, usage) -> list[str]:
        # Deterministic queries: the scenario and its sentences. Topic queries from
        # config/query_expansion.yaml are added at retrieval time (see retrieval.retrieve).
        base = scenario_queries(scenario)
        if sel.model == SKIP:
            return base
        cfg = self.settings["analyze"]
        system = ANALYZE_SYSTEM.replace("{max_queries}", str(cfg["max_queries"]))
        comp = await self.router.call(
            step="analyze", chain=sel.chain, system=system, user=f"Scenario:\n{scenario}",
            max_tokens=cfg["max_tokens"], json_mode=True, budget=budget, usage=usage, validate=parse_json,
        )
        data = parse_json(comp.text)
        queries = [str(q) for q in data.get("search_queries", []) if str(q).strip()][: cfg["max_queries"]]
        extra = [str(a) for a in data.get("activities", [])][:4]
        return base + queries + extra

    def _context(self, hits: list[Hit]) -> tuple[str, dict[str, Any]]:
        blocks, refmap = [], {}
        for i, h in enumerate(order_for_context(hits), start=1):
            c = h.chunk
            m = self.corpus.meta[c.document]
            status = m.status
            if m.status == "superseded" and m.superseded_by:
                status = f"superseded by {m.superseded_by}"
            elif m.status == "amended" and m.amended_by:
                status = f"in force, partly amended by {', '.join(m.amended_by)}"
            elif m.status == "guidance":
                status = "guidance only (FAQ; circulars prevail on conflict)"
            elif m.redline:
                status = "in force per its date, but supplied as a tracked-changes copy: flag reliance on it"
            ref = f"C{i}"
            refmap[ref] = c
            blocks.append(f"[{ref}] document: {c.document} | page: {c.page} | {m.issuer} {m.date} | status: {status}\n{c.text}")
        return "\n\n".join(blocks), refmap

    async def _draft(self, scenario: str, hits: list[Hit], sel: StepSelection, budget, usage,
                     context: tuple[str, dict] | None = None) -> tuple[dict, dict]:
        context, refmap = context or self._context(hits)
        user = f"Today is {self.corpus.as_of}.\n\nScenario:\n{scenario}\n\nSource excerpts:\n\n{context}\n\nReturn the JSON answer."
        comp = await self.router.call(
            step="draft", chain=sel.chain, system=DRAFT_SYSTEM, user=user,
            max_tokens=self.settings["draft"]["max_tokens"], json_mode=True, budget=budget, usage=usage,
            validate=_validate_draft, hedge_after_s=self.settings["draft"].get("hedge_after_s"),
        )
        return parse_json(comp.text), refmap

    def _check_citations(self, draft: dict, refmap: dict, report: VerificationReport) -> dict:
        thr = float(self.settings["quote_match_threshold"])
        out = {"plan": [], "not_allowed": [], "open_questions": [], "documents_relied_on": []}

        def fix(cits: list) -> list[dict]:
            good, seen = [], set()
            for c in cits or []:
                if not isinstance(c, dict):
                    continue
                report.citations_total += 1
                chunk = refmap.get(str(c.get("chunk", "")).strip().upper())
                doc = chunk.document if chunk else self.corpus.resolve_document(str(c.get("document", "")))
                try:
                    page = chunk.page if chunk else int(c.get("page"))
                except (TypeError, ValueError):
                    page = None
                res = check_quote(self.corpus, doc, page, str(c.get("quote", "")), thr)
                if not res.ok:
                    report.citations_dropped += 1
                    continue
                report.citations_ok += 1
                report.citations_repaired += int(res.repaired)
                key = (res.document, res.page, res.quote[:60])
                if key in seen:
                    continue
                seen.add(key)
                good.append({"document": res.document, "page": res.page, "quote": res.quote})
            return good

        for item in draft.get("plan", []) or []:
            if not isinstance(item, dict):
                continue
            cits = fix(item.get("citations"))
            if cits:
                out["plan"].append({"step": str(item.get("step", "")), "why": str(item.get("why", "")), "citations": cits})
            else:
                report.claims_removed.append(f"plan: {item.get('step', '')}")
        for item in draft.get("not_allowed", []) or []:
            if not isinstance(item, dict):
                continue
            cits = fix(item.get("citations"))
            if cits:
                out["not_allowed"].append({"what": str(item.get("what", "")), "alternative": str(item.get("alternative", "")), "citations": cits})
            else:
                report.claims_removed.append(f"not_allowed: {item.get('what', '')}")
        for q in draft.get("open_questions", []) or []:
            if isinstance(q, dict) and q.get("question"):
                out["open_questions"].append({"question": str(q["question"]), "why_unclear": str(q.get("why_unclear", ""))})
        for r in draft.get("documents_relied_on", []) or []:
            if isinstance(r, dict) and r.get("document"):
                doc = self.corpus.resolve_document(str(r["document"]))
                old = self.corpus.resolve_document(str(r.get("instead_of", ""))) if r.get("instead_of") else ""
                if doc is None or old is None:
                    continue  # never show a file name that is not one of the 16 documents
                out["documents_relied_on"].append({"document": doc, "instead_of": old or "", "reason": str(r.get("reason", ""))})
        return _replace_labels(out, refmap)

    async def _maybe_escalate(self, scenario, hits, ctx, sel: StepSelection, budget, usage, draft, answer, report):
        """Cascade (FrugalGPT-style), using signals that cost nothing: if the deterministic quote
        check rejected too many of the draft's citations, or too few cited claims are left (a thin
        answer, typically from a weaker fallback model), redraft once with the next model in the
        chain and keep the better of the two answers. This keeps answer quality from depending
        on which model happened to be reachable."""
        limit = self.settings["draft"].get("escalate_if_dropped_over")
        if limit is None:
            return draft, answer
        used = [c.model for c in usage.calls if c.step == "draft"]
        chain = sel.chain
        rest = chain[chain.index(used[-1]) + 1:] if used and used[-1] in chain else []
        total = report.citations_total
        dropped_rate = report.citations_dropped / total if total else 1.0
        n_claims = len(answer["plan"]) + len(answer["not_allowed"])
        min_claims = int(self.settings["draft"].get("escalate_if_claims_below") or 1)
        if not rest or (n_claims >= min_claims and dropped_rate <= limit):
            return draft, answer
        report.escalated = f"{used[-1] if used else '?'} -> {rest[0]} (dropped {dropped_rate:.0%}, {n_claims} claims left)"
        try:
            draft2, refmap = await self._draft(scenario, hits, StepSelection(rest[0], rest[1:]), budget, usage, ctx)
        except BudgetExceeded:
            return draft, answer  # no money left for a second draft: keep the first, it passed the quote check
        report2 = VerificationReport()
        answer2 = await asyncio.to_thread(self._check_citations, draft2, refmap, report2)
        if len(answer2["plan"]) + len(answer2["not_allowed"]) >= n_claims:
            report.citations_total += report2.citations_total
            report.citations_dropped += report2.citations_dropped
            report.citations_ok, report.citations_repaired = report2.citations_ok, report2.citations_repaired
            return draft2, answer2
        return draft, answer

    async def _verify(self, answer: dict, sel: StepSelection, budget, usage, report: VerificationReport) -> dict:
        claims = []
        for kind in ("plan", "not_allowed"):
            for i, item in enumerate(answer[kind]):
                text = item.get("step") or item.get("what")
                if kind == "plan" and item.get("why"):
                    text += f" (because: {item['why']})"
                if kind == "not_allowed":
                    text = f"NOT ALLOWED: {text}"
                quotes = "\n".join(f'  - [{c["document"]} p.{c["page"]}] "{c["quote"]}"' for c in item["citations"])
                claims.append((kind, i, f"Claim {len(claims) + 1}: {text}\nCited passages:\n{quotes}"))
        if not claims:
            return answer
        comp = await self.router.call(
            step="verify", chain=sel.chain, system=VERIFY_SYSTEM, user="\n\n".join(c[2] for c in claims),
            max_tokens=self.settings["verify"]["max_tokens"], json_mode=True, budget=budget, usage=usage,
            validate=parse_json,
        )
        verdicts = {}
        for v in parse_json(comp.text).get("verdicts", []):
            try:
                verdicts[int(v["id"])] = (str(v.get("verdict", "")).lower(), str(v.get("reason", "")))
            except (KeyError, TypeError, ValueError):
                continue
        drop: dict[str, set[int]] = {"plan": set(), "not_allowed": set()}
        for n, (kind, i, _) in enumerate(claims, start=1):
            verdict, reason = verdicts.get(n, ("supported", ""))
            if verdict == "unsupported":
                drop[kind].add(i)
                item = answer[kind][i]
                label = item.get("step") or item.get("what")
                report.llm_unsupported.append(f"{kind}: {label} ({reason})")
                # Keep the point visible to the user as an open question rather than silently losing it.
                answer["open_questions"].append({
                    "question": f"Is this required/permitted: {label}?",
                    "why_unclear": f"The draft claimed it, but the cited text does not establish it ({reason}).",
                })
        for kind in drop:
            answer[kind] = [x for j, x in enumerate(answer[kind]) if j not in drop[kind]]
        return answer

    # ---------------- entry point ----------------

    async def run(self, scenario: str, *, max_cost_usd: float | None = None, selection: dict[str, StepSelection] | None = None,
                  usage: UsageTracker | None = None) -> PipelineResult:
        if not scenario or len(scenario.strip()) < 10:
            raise InvalidRequest("scenario must be at least 10 characters")
        sel = selection or self.selection
        budget = RequestBudget(cap=max_cost_usd)
        usage = usage if usage is not None else UsageTracker()  # the server passes one in to report spend on timeout
        report = VerificationReport()
        t0 = time.perf_counter()

        try:
            queries = await self._analyze(scenario, sel["analyze"], budget, usage)
            r = self.settings["retrieval"]
            hits = await asyncio.to_thread(retrieve, self.retriever, scenario, queries, self.expansion,
                                           r["top_k_per_query"], r["max_chunks"], int(r.get("expansion_chunks", 0)))
            ctx = self._context(hits)
            draft, refmap = await self._draft(scenario, hits, sel["draft"], budget, usage, ctx)
            answer = await asyncio.to_thread(self._check_citations, draft, refmap, report)
            draft, answer = await self._maybe_escalate(scenario, hits, ctx, sel["draft"], budget, usage, draft, answer, report)
            if sel["verify"].model != SKIP:
                answer = await self._verify(answer, sel["verify"], budget, usage, report)
        except PlannerError as e:
            # A failed request may already have paid for some calls: report it, so the
            # per-request costs a client sees always add up to the server's ledger.
            e.usage = {"cost_usd": round(usage.cost, 6), "input_tokens": usage.input_tokens,
                       "output_tokens": usage.output_tokens, "latency_ms": int((time.perf_counter() - t0) * 1000)}
            raise

        used = []
        for step in ("analyze", "draft", "verify"):
            # The model that produced an answer, not a cancelled or timed-out call charged afterwards.
            models = [c.model for c in usage.calls if c.step == step and c.output_tokens > 0]
            if models:
                used.append({"step": step, "model": models[-1]})
        return PipelineResult(
            answer=answer, usage=usage, latency_ms=(time.perf_counter() - t0) * 1000, models=used,
            report=report, draft_raw=draft, retrieved=[h.chunk.id for h in hits],
        )
