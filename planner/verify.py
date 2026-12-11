"""Deterministic citation checking.

The drafter must quote its sources verbatim. Here we check every quote against
the text of the page it cites:

* exact match after normalisation (case, whitespace, quotes, dashes) -> ok;
* otherwise a fuzzy alignment (RapidFuzz partial ratio) against the cited page,
  then the rest of the same document, then the whole corpus. If the quote is
  found elsewhere with a high score, the citation is *repaired* (page or
  document corrected) and the quote replaced by the exact source span.
* below the threshold the citation is dropped.

A claim left with no valid citation is removed from the answer. This step is
free (no LLM), so it always runs; the optional LLM ``verify`` step then checks
that the (now real) quotes actually support the claim.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from rapidfuzz import fuzz

from .corpus import Corpus


def norm(s: str, lower: bool = True) -> str:
    s = unicodedata.normalize("NFKC", s)
    if lower:
        s = s.lower()
    s = s.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    s = s.replace("–", "-").replace("—", "-").replace("─", "-")
    s = re.sub(r"(\w)-\s+(\w)", r"\1\2", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;:,\"'")


@dataclass
class QuoteCheck:
    ok: bool
    document: str | None
    page: int | None
    quote: str
    score: float
    repaired: bool = False


def _align(quote_n: str, page_text: str) -> tuple[float, str]:
    """Score how well the (normalised, lower-case) quote occurs in the page; return the
    matching page span with its original capitalisation."""
    page_c = norm(page_text, lower=False)
    page_n = page_c.lower()
    if not quote_n:
        return 0.0, ""
    if quote_n in page_n:
        i = page_n.index(quote_n)
        return 100.0, page_c[i : i + len(quote_n)]
    if len(quote_n) > len(page_n):
        return 0.0, ""
    al = fuzz.partial_ratio_alignment(quote_n, page_n, score_cutoff=60)
    if al is None:
        return 0.0, ""
    span = page_c[al.dest_start : al.dest_end] if len(page_c) == len(page_n) else page_n[al.dest_start : al.dest_end]
    return al.score, span.strip()


def check_quote(corpus: Corpus, document: str | None, page: int | None, quote: str, threshold: float = 0.82) -> QuoteCheck:
    q = norm(quote)
    if len(q.split()) < 3:
        return QuoteCheck(False, document, page, quote, 0.0)
    cut = threshold * 100

    def try_pages(pages):
        best = (0.0, None, None, "")
        for d, p in pages:
            text = corpus.pages.get((d, p))
            if text is None:
                continue
            score, span = _align(q, text)
            if score > best[0]:
                best = (score, d, p, span)
                if score >= 99.9:
                    break
        return best

    if document and page is not None:
        s, d, p, span = try_pages([(document, page)])
        if s >= cut:
            return QuoteCheck(True, d, p, span, s / 100)
    if document:
        s, d, p, span = try_pages([(document, pg) for pg in corpus.doc_pages(document)])
        if s >= cut:
            return QuoteCheck(True, d, p, span, s / 100, repaired=True)
    s, d, p, span = try_pages(list(corpus.pages.keys()))
    if s >= cut:
        return QuoteCheck(True, d, p, span, s / 100, repaired=True)
    return QuoteCheck(False, document, page, quote, s / 100)


@dataclass
class VerificationReport:
    citations_total: int = 0
    citations_ok: int = 0
    citations_repaired: int = 0
    citations_dropped: int = 0
    claims_removed: list[str] = field(default_factory=list)
    llm_unsupported: list[str] = field(default_factory=list)
    escalated: str = ""  # set when the draft was redone by the next model (cascade)
