"""Hybrid retrieval over page chunks: BM25 + a local embedding model.

BM25 handles the precise regulatory jargon ("static IP", "black box", "OPS",
"empanelment"); a small local embedding model (see embeddings.py) handles
paraphrase. No embedding *API* is used, so any chat model can still be plugged
in. Measured on the eval set (share of key-point source pages retrieved,
scenario-only queries): BM25 59% at 14 chunks; hybrid 72% at 14, 80% at 20,
81% at 24. Recall is further helped by:

1. a small domain synonym table (black box <-> blackbox, 2FA <-> two factor ...);
2. several search queries per scenario (scenario sentences + ``analyze`` LLM step);
3. reciprocal-rank fusion across queries and both retrievers;
4. status weighting so in-force text outranks superseded text;
5. amendment links: when a page that was amended is retrieved, the page that amends it
   comes along (``amended_pages`` in config/documents.yaml).
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from rank_bm25 import BM25Okapi

from .corpus import Chunk, Corpus

if TYPE_CHECKING:
    from .embeddings import DenseIndex

STOP = set(
    """a an the of to in for on and or is are be by with as at from that this it its into any such shall may
    can will would should must not no all their they them which who whom what when where how per than then
    there these those has have had been being do does did so if only also other others via under over upon
    i ii iii iv v vi vii viii ix x""".split()
)

MAX_AMENDING = 6  # most extra chunks that amendment links may add to one request

# Each group is treated as one concept: a query mentioning any form expands to all forms.
SYNONYMS = [
    ["black box", "blackbox", "black-box"],
    ["white box", "whitebox", "white-box", "execution algo"],
    ["two factor", "2fa", "two-factor"],
    ["static ip", "whitelisted ip", "ip whitelisting"],
    ["algo provider", "algo vendor", "fintech", "vendor"],
    ["research analyst", "ra"],
    ["tech savvy", "tech-savvy", "own algos", "programming knowledge"],
    ["orders per second", "ops", "tops", "threshold"],
    ["api key", "api keys"],
    ["empanelment", "empanelled", "empaneled", "empanel"],
    ["stock broker", "broker", "trading member", "tm"],
    ["kill switch", "rogue algo"],
    ["market order", "ioc", "immediate or cancel"],
    ["mock", "simulation", "mock trading session"],
]


def _stem(tok: str) -> str:
    for suf in ("ings", "ing", "ies", "es", "s"):
        if len(tok) > 4 and tok.endswith(suf):
            return tok[: -len(suf)] + ("y" if suf == "ies" else "")
    return tok


def tokenize(text: str) -> list[str]:
    text = text.lower().replace("-", " ")
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text) if t not in STOP and len(t) > 1]


def expand_query(q: str) -> str:
    low = q.lower()
    extra = []
    for group in SYNONYMS:
        if any(re.search(r"\b" + re.escape(g) + r"\b", low) for g in group):
            extra.extend(group)
    return q + (" " + " ".join(extra) if extra else "")


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, corpus: Corpus, superseded_weight: float = 0.35, guidance_weight: float = 0.8,
                 dense: "DenseIndex | None | bool" = True):
        self.corpus = corpus
        if dense is True:
            from .embeddings import DenseIndex

            dense = DenseIndex.load(corpus.chunks, corpus.index_file)
        self.dense = dense or None
        self.superseded_weight = superseded_weight
        self.guidance_weight = guidance_weight
        # Prefix every chunk with its document title so "SEBI master circular research analyst" style
        # queries can match on title words too.
        docs = [tokenize(corpus.meta[c.document].title + " " + c.text) for c in corpus.chunks]
        self.bm25 = BM25Okapi(docs)

    def _weight(self, chunk: Chunk) -> float:
        status = self.corpus.meta[chunk.document].status
        if status == "not_yet_issued":
            return 0.0
        if status == "superseded":
            return self.superseded_weight
        if status == "guidance":
            return self.guidance_weight
        return 1.0

    def search(self, query: str, k: int = 8) -> list[Hit]:
        toks = tokenize(expand_query(query))
        if not toks:
            return []
        scores = self.bm25.get_scores(toks)
        ranked = sorted(
            ((s * self._weight(c), c) for s, c in zip(scores, self.corpus.chunks)
             if s > 0 and self._weight(c) > 0),
            key=lambda x: -x[0],
        )
        return [Hit(c, float(s)) for s, c in ranked[:k]]

    def multi_search(self, queries: list[str], k_per_query: int = 8, max_chunks: int = 14) -> list[Hit]:
        """Reciprocal-rank fusion across queries, then add the in-force replacement for any
        superseded chunk that made the cut so the drafter can compare the two."""
        fused: dict[str, float] = defaultdict(float)
        best: dict[str, Hit] = {}
        for q in queries:
            for rank, h in enumerate(self.search(q, k_per_query)):
                fused[h.chunk.id] += 1.0 / (60 + rank)
                if h.chunk.id not in best or h.score > best[h.chunk.id].score:
                    best[h.chunk.id] = h
            if self.dense is not None:
                for rank, (pos, sim) in enumerate(self.dense.search(q, k_per_query)):
                    c = self.corpus.chunks[pos]
                    if self._weight(c) <= 0:
                        continue
                    fused[c.id] += self._weight(c) / (60 + rank)
                    best.setdefault(c.id, Hit(c, sim))
        order = sorted(fused, key=lambda cid: -fused[cid])[:max_chunks]
        hits = [Hit(best[cid].chunk, fused[cid]) for cid in order]

        # If a superseded chunk is in, pull the closest chunk from the document that replaced it.
        seen = {h.chunk.id for h in hits}
        for h in list(hits):
            meta = self.corpus.meta[h.chunk.document]
            if meta.status == "superseded" and meta.superseded_by:
                repl = self._closest_in_doc(h.chunk.text, meta.superseded_by)
                if repl and repl.id not in seen:
                    hits.append(Hit(repl, h.score * 0.99))
                    seen.add(repl.id)

        # If an amended page is in, bring the page that amends it. The links are page-level and
        # hand-checked, so this cannot miss the way a similarity search can.
        added = 0
        for h in list(hits):
            meta = self.corpus.meta[h.chunk.document]
            for target in (meta.amended_pages or {}).get(h.chunk.page, []):
                for c in self.corpus.chunks:
                    if (c.document, c.page) == (target["document"], target["page"]) and c.id not in seen and added < MAX_AMENDING:
                        hits.append(Hit(c, h.score * 0.99))
                        seen.add(c.id)
                        added += 1
        return hits

    def _closest_in_doc(self, text: str, document: str) -> Chunk | None:
        toks = tokenize(text)[:60]
        if not toks:
            return None
        scores = self.bm25.get_scores(toks)
        best, best_s = None, -math.inf
        for s, c in zip(scores, self.corpus.chunks):
            if c.document == document and s > best_s:
                best, best_s = c, s
        return best


def load_query_expansion(path=None) -> list[tuple["re.Pattern", list[str]]]:
    """Topics from config/query_expansion.yaml: (trigger regex, queries)."""
    import re as _re

    import yaml

    from .config import ROOT, _env_path
    path = path or _env_path("PLANNER_QUERY_EXPANSION_FILE", ROOT / "config" / "query_expansion.yaml")
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [(_re.compile(t["when"], _re.I), [str(q) for q in t.get("queries", [])])
            for t in (data.get("topics") or {}).values()]


def scenario_queries(scenario: str, expansion=()) -> list[str]:
    """The scenario and its sentences (the queries that decide the main context)."""
    import re as _re
    return [scenario] + [s for s in _re.split(r"(?<=[.?!])\s+", scenario) if len(s.split()) >= 4][:4]


def topic_queries(scenario: str, expansion) -> list[str]:
    """Regulatory phrasings of every topic the scenario touches (config/query_expansion.yaml)."""
    out: list[str] = []
    for pattern, extra in expansion:
        if pattern.search(scenario):
            out += [q for q in extra if q not in out]
    return out


def retrieve(retriever, scenario: str, queries: list[str], expansion, k: int, size: int, extra: int) -> list:
    """Main context from the scenario's own queries; then up to ``extra`` chunks from topic queries,
    added on top so they can never push out what the scenario itself found."""
    hits = retriever.multi_search(queries, k, size)
    topics = topic_queries(scenario, expansion)
    if not topics or extra <= 0:
        return hits
    seen = {h.chunk.id for h in hits}
    more = []
    # First the best match of each topic query (a specific phrase like "criteria for empanelment of algo
    # provider" should bring its own page), then the fused ranking of all topic queries.
    for q in topics:
        best = next((h for h in retriever.multi_search([q], k, 3) if h.chunk.id not in seen), None)
        if best is not None and len(more) < extra:
            more.append(best)
            seen.add(best.chunk.id)
    for h in retriever.multi_search(topics, k, size):
        if len(more) >= extra:
            break
        if h.chunk.id not in seen:
            more.append(h)
            seen.add(h.chunk.id)
    return hits + more
