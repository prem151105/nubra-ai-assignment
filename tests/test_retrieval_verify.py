from planner.corpus import get_corpus
from planner.retrieval import Retriever, tokenize
from planner.verify import check_quote

F01 = "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf"


def test_index_covers_all_documents():
    c = get_corpus()
    assert len(c.documents) == 16
    assert len(c.pages) > 550


def test_exact_quote_verifies():
    c = get_corpus()
    r = check_quote(c, F01, 3, "not permit open APIs and allow access only through a unique vendor client specific API key")
    assert r.ok and not r.repaired and r.page == 3


def test_wrong_page_is_repaired():
    c = get_corpus()
    r = check_quote(c, F01, 1, "Register as a Research Analyst and maintain a detailed research report for each such algo")
    assert r.ok and r.repaired and r.page == 5


def test_invented_quote_is_rejected():
    c = get_corpus()
    r = check_quote(c, "03_NSE_2025-05-05_Implementation-Standards.pdf", 2, "brokers may let fintechs share one API key across all their users")
    assert not r.ok


def test_retrieval_finds_static_ip_circular():
    r = Retriever(get_corpus())
    hits = r.multi_search(["static IP tech savvy retail investor undertaking"], 8, 6)
    assert any(h.chunk.document.startswith("12_") for h in hits[:3])


def test_superseded_documents_rank_below_replacement():
    r = Retriever(get_corpus())
    hits = r.search("Algo orders with order type as Market Order are not permitted", 10)
    docs = [h.chunk.document[:2] for h in hits]
    assert "11" in docs
    if "10" in docs:
        assert docs.index("11") < docs.index("10")


def test_document_name_resolution():
    c = get_corpus()
    assert c.resolve_document("doc 05") .startswith("05_")
    assert c.resolve_document("14_SEBI_RA-Regulations_as-of-2026-10-10.pdf").startswith("14_")
    assert tokenize("Two-factor authentication") == ["two", "factor", "authentication"]
