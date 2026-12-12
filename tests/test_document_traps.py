"""The traps in the source files: deleted text, missing text, amendments and dates."""
import pytest

from planner.corpus import Corpus, as_of_date, get_corpus, load_doc_meta, meta_as_of
from planner.retrieval import Retriever

F02, F03, F08, F10, F11, F12, F16 = (
    "02_SEBI_2025-09-30_Glide-Path.pdf", "03_NSE_2025-05-05_Implementation-Standards.pdf",
    "08_NSE_2025-09-19_Corrigendum.pdf", "10_NSE_2025-04-29_Trading-Software-Circular.pdf",
    "11_NSE_2026-04-30_Trading-Software-Circular.pdf", "12_NSE_2026-11-20_Static-IP-Undertaking.pdf",
    "16_SEBI_2026-06_Trading-Software-and-2FA.pdf",
)


def flat(text):
    return " ".join(text.split())


def test_struck_out_text_is_removed_and_inserted_text_kept():
    page = flat(get_corpus().pages[(F16, 64)])
    assert "vetted by SCOT" in page
    assert "Technology Committee" not in page
    assert "six months" not in page and "a year" in page


def test_sentences_missing_from_the_text_layer_are_recovered():
    c = get_corpus()
    p4, p6 = flat(c.pages[(F03, 4)]), flat(c.pages[(F03, 6)])
    assert "shall also include retail investors who get the Algos developed through third parties" in p4
    assert p4.index("shall also include") < p4.index("D. Broker generated algos")
    assert "should be hosted on brokers' cloud servers" in p6


def test_repealed_wording_in_footnotes_is_dropped():
    c = get_corpus()
    ra = {p: flat(t) for (d, p), t in c.pages.items() if d.startswith("14_")}
    everything = " ".join(ra.values())
    assert "experience of at least five years in activities relating to financial products" not in everything
    assert "read as under" not in everything
    assert "A graduate degree or any equivalent educational qualification" in ra[10]  # the live rule stays
    assert "w.e.f." in everything  # and so do the notes saying when it changed


def test_amended_page_brings_the_amending_page():
    hits = Retriever(get_corpus(), dense=False).multi_search(["criteria for empanelment of algo provider Annexure 2"], 8, 6)
    text = " ".join(h.chunk.text for h in hits if h.chunk.document == F08)
    assert "provisional empanelment" in flat(text)


def test_amendment_links_point_at_real_pages():
    c = get_corpus()
    for f, m in load_doc_meta().items():
        for page, targets in (m.amended_pages or {}).items():
            assert (f, page) in c.pages
            for t in targets:
                assert (t["document"], t["page"]) in c.pages and t["document"] in m.amended_by


def test_as_of_date_before_the_replacement():
    m = meta_as_of(load_doc_meta(), "2026-01-01")
    assert m[F10].status == "in_force"  # circular 11 (Apr 2026) does not exist yet
    assert m[F11].status == m[F12].status == "not_yet_issued"
    assert m[F02].status == "in_force"
    r = Retriever(Corpus(as_of="2026-01-01"), dense=False)
    docs = {h.chunk.document for h in r.multi_search(["static IP tech-savvy undertaking", "market orders algo"], 12, 24)}
    assert docs and not docs & {F11, F12}


def test_as_of_date_env(monkeypatch):
    monkeypatch.setenv("AS_OF_DATE", "2026-01-01")
    assert as_of_date() == "2026-01-01"
    monkeypatch.setenv("AS_OF_DATE", "last week")
    with pytest.raises(ValueError, match="AS_OF_DATE"):
        as_of_date()
