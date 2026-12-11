"""Scoring one answer against one eval scenario.

Metrics (all in [0, 1]):

accuracy
    Share of the scenario's key points the answer covers. Judged by an LLM
    (one call per answer, temperature 0, cached) that sees the scenario, the
    answer and the key points. Offline fallback: keyword groups per key point.

citation_recall
    Share of required source documents (groups of acceptable alternatives) the
    answer cites at least once.

hallucination_rate
    Share of claims (plan steps + not-allowed items) that are unsupported:
      * no citation at all, or
      * a citation whose quote is not on the cited page (strict check, no repair), or
      * the judge says the quoted text does not support the claim, or
      * every citation points to a document listed as superseded for this scenario.

context_recall (retrieval only, reported separately - not part of quality)
    Share of key points whose source page (as annotated in the eval set) was
    among the excerpts given to the drafter. Same idea as Ragas "context
    recall": it separates "retrieval never found it" from "the model ignored it".

quality = 0.6 * accuracy + 0.2 * citation_recall + 0.2 * (1 - hallucination_rate)
    This is the number the optimizer compares with --min-quality.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..corpus import Corpus
from ..llm.limits import RequestBudget, UsageTracker
from ..llm.router import Router
from ..pipeline import parse_json
from ..verify import check_quote

W_ACC, W_CIT, W_HAL = 0.6, 0.2, 0.2

JUDGE_SYSTEM = """You grade answers of a regulatory compliance assistant. Be strict and literal.

You get: a scenario, the assistant's answer (plan steps, not-allowed items, open questions, each claim numbered), a list of KEY POINTS a correct answer must contain, and for each claim the exact source quotes it cites.

1. For each key point decide "covered": true if the answer states the point (wording may differ; it may appear in any section, but an open-question key point is only covered if the answer flags that point as unclear / not settled by the documents). Partial coverage of a multi-part point counts as covered only if the main requirement is present.
2. For each numbered claim decide "supported": true only if its cited quotes, read on their own, state or directly imply the claim.

Return JSON only:
{"key_points": [{"id": <n>, "covered": true|false}], "claims": [{"id": <n>, "supported": true|false}]}"""


@dataclass
class ScoreResult:
    accuracy: float
    citation_recall: float
    hallucination_rate: float
    quality: float
    n_claims: int
    unsupported_claims: list[str] = field(default_factory=list)
    missed_key_points: list[str] = field(default_factory=list)
    judge_cost: float = 0.0
    judged_by: str = "keywords"


def _claims(answer: dict) -> list[tuple[str, dict]]:
    out = []
    for item in answer.get("plan", []):
        out.append((f"PLAN: {item.get('step', '')} — {item.get('why', '')}", item))
    for item in answer.get("not_allowed", []):
        out.append((f"NOT ALLOWED: {item.get('what', '')} — alternative: {item.get('alternative', '')}", item))
    return out


def _answer_text(answer: dict) -> str:
    parts = []
    for t, _ in _claims(answer):
        parts.append(t)
    for q in answer.get("open_questions", []):
        parts.append(f"OPEN QUESTION: {q.get('question', '')} — {q.get('why_unclear', '')}")
    for r in answer.get("documents_relied_on", []):
        parts.append(f"RELIED ON: {r.get('document', '')} instead of {r.get('instead_of', '')}: {r.get('reason', '')}")
    return "\n".join(parts)


def _keyword_covered(kp: dict, text: str) -> bool:
    low = text.lower().replace("-", " ")
    for group in kp.get("keywords", []):
        if not any(term.lower().replace("-", " ") in low for term in group):
            return False
    return True


def citation_recall(scenario: dict, answer: dict) -> float:
    req = scenario.get("required_citations", [])
    if not req:
        return 1.0
    cited = {c["document"] for _, item in _claims(answer) for c in item.get("citations", [])}
    return sum(1 for g in req if cited & set(g["any_of"])) / len(req)


def deterministic_unsupported(corpus: Corpus, scenario: dict, answer: dict) -> dict[int, str]:
    """Claim index -> reason, for problems detectable without a model."""
    avoid = set(scenario.get("avoid_as_current", []))
    bad: dict[int, str] = {}
    for i, (label, item) in enumerate(_claims(answer)):
        cits = item.get("citations", [])
        if not cits:
            bad[i] = "no citation"
            continue
        for c in cits:
            doc = corpus.resolve_document(str(c.get("document", "")))
            try:
                page = int(c.get("page"))
            except (TypeError, ValueError):
                page = None
            res = check_quote(corpus, doc, page, str(c.get("quote", "")), 0.9)
            if not res.ok or res.repaired:
                bad[i] = f"quote not found on {c.get('document')} p.{c.get('page')}"
                break
        else:
            if avoid and all(corpus.resolve_document(str(c.get("document", ""))) in avoid for c in cits):
                bad[i] = "relies only on a superseded document"
    return bad


async def score_answer(corpus: Corpus, scenario: dict, answer: dict, *, router: Router | None = None,
                       judge_chain: list[str] | None = None, budget: RequestBudget | None = None) -> ScoreResult:
    kps = scenario["key_points"]
    claims = _claims(answer)
    det_bad = deterministic_unsupported(corpus, scenario, answer)
    text = _answer_text(answer)
    cr = citation_recall(scenario, answer)

    covered = [_keyword_covered(k, text) for k in kps]
    supported = [i not in det_bad for i in range(len(claims))]
    judged_by, judge_cost = "keywords", 0.0

    if router is not None and judge_chain:
        lines = [f"SCENARIO:\n{scenario['scenario']}", "", "ANSWER:"]
        for n, (label, item) in enumerate(claims, start=1):
            quotes = " | ".join(f'[{c.get("document", "")[:2]} p.{c.get("page")}] "{c.get("quote", "")}"' for c in item.get("citations", []))
            lines.append(f"Claim {n}: {label}\n   cites: {quotes or '(none)'}")
        for q in answer.get("open_questions", []):
            lines.append(f"Open question: {q.get('question', '')} — {q.get('why_unclear', '')}")
        lines += ["", "KEY POINTS:"]
        lines += [f"{n}. [{k['kind']}] {k['text']}" for n, k in enumerate(kps, start=1)]
        usage = UsageTracker()
        comp = await router.call(step="judge", chain=judge_chain, system=JUDGE_SYSTEM, user="\n".join(lines),
                                 max_tokens=1500, json_mode=True, budget=budget, usage=usage, validate=parse_json,
                                 max_retries=6)  # a consistent judge matters more than speed
        data = parse_json(comp.text)
        judge_cost = usage.cost
        judged_by = comp.model_id
        kp_v = {int(x["id"]): bool(x.get("covered")) for x in data.get("key_points", []) if str(x.get("id", "")).isdigit() or isinstance(x.get("id"), int)}
        cl_v = {int(x["id"]): bool(x.get("supported")) for x in data.get("claims", []) if str(x.get("id", "")).isdigit() or isinstance(x.get("id"), int)}
        covered = [kp_v.get(n, False) for n in range(1, len(kps) + 1)]
        supported = [supported[i] and cl_v.get(i + 1, True) for i in range(len(claims))]

    acc = sum(covered) / len(kps) if kps else 1.0
    hal = (sum(1 for s in supported if not s) / len(claims)) if claims else 0.0
    # An answer with no claims at all cannot be "hallucination free" if the scenario expects plan/not-allowed points.
    if not claims and any(k["kind"] != "open_question" for k in kps):
        hal = 1.0
    q = W_ACC * acc + W_CIT * cr + W_HAL * (1 - hal)
    return ScoreResult(
        accuracy=acc, citation_recall=cr, hallucination_rate=hal, quality=q, n_claims=len(claims),
        unsupported_claims=[claims[i][0][:160] + (f" [{det_bad[i]}]" if i in det_bad else " [judge]") for i, s in enumerate(supported) if not s],
        missed_key_points=[k["text"][:160] for k, c in zip(kps, covered) if not c],
        judge_cost=judge_cost, judged_by=judged_by,
    )


def load_scenarios(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip() and not re.match(r"^\s*//", line)]


_SRC = re.compile(r"\s*(\d\d)\s*p(\d+)(?:-(\d+))?")


def key_point_sources(source: str) -> list[tuple[str, int, int]]:
    """'03 p2; 05 p12-14 (10.11)' -> [('03', 2, 2), ('05', 12, 14)]"""
    out = []
    for part in (source or "").split(";"):
        m = _SRC.match(part)
        if m:
            out.append((m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))))
    return out


def context_recall(corpus: Corpus, scenario: dict, retrieved_ids: list[str]) -> float | None:
    pages = {(corpus.by_id[i].document[:2], corpus.by_id[i].page) for i in retrieved_ids if i in corpus.by_id}
    hits = tot = 0
    for kp in scenario.get("key_points", []):
        srcs = key_point_sources(kp.get("source", ""))
        if srcs:
            tot += 1
            hits += any((d, p) in pages for d, a, b in srcs for p in range(a, b + 1))
    return hits / tot if tot else None
