import asyncio
import json

from planner.corpus import Chunk
from planner.pipeline import order_for_context
from planner.retrieval import Hit
from planner.runtime import build_runtime
from planner.testing.fake_llm import FakeLLM


def h(doc, page, score):
    return Hit(Chunk(f"{doc}-p{page}", doc, page, "text", False), score)


def test_context_order_puts_best_groups_at_both_ends():
    hits = [h("A", 3, 0.9), h("A", 1, 0.5), h("B", 2, 0.8), h("C", 1, 0.7), h("D", 9, 0.6)]
    order = [(x.chunk.document, x.chunk.page) for x in order_for_context(hits)]
    # groups by best score: A(0.9) B(0.8) C(0.7) D(0.6) -> A, C, D, B ; pages sorted inside a group
    assert order == [("A", 1), ("A", 3), ("C", 1), ("D", 9), ("B", 2)]


def test_draft_escalates_when_quote_check_rejects_citations(monkeypatch):
    """First drafter invents quotes (all rejected) -> pipeline redrafts with the next model."""
    fake = FakeLLM(latency_ms=1)
    original = fake.handle

    async def handle(body):
        status, resp, headers = await original(body)
        if body["model"] == "fake-medium" and "plan" in resp["choices"][0]["message"]["content"]:
            bad = {"plan": [{"step": "Do X", "why": "y", "citations": [{"chunk": "C1", "quote": "this sentence is not in any document at all"}]}],
                   "not_allowed": [], "open_questions": [], "documents_relied_on": []}
            resp["choices"][0]["message"]["content"] = json.dumps(bad)
        return status, resp, headers

    fake.handle = handle
    rt = build_runtime(transport=fake.transport())
    res = asyncio.run(rt.pipeline.run("A broker wants to offer API trading to retail clients."))
    assert res.report.escalated.startswith("fake-medium -> fake-large")
    assert res.answer["plan"], "the escalated draft (real quotes) should survive"
    assert [c.model for c in res.usage.calls if c.step == "draft"] == ["fake-medium", "fake-large"]


def test_thin_answer_from_a_weak_model_is_redrafted_by_the_next(monkeypatch):
    """A valid but thin answer (one cited claim) is redrafted by the next model; the fuller answer is kept."""
    fake = FakeLLM(latency_ms=1)
    original = fake.handle

    async def handle(body):
        status, resp, headers = await original(body)
        content = resp["choices"][0]["message"]["content"]
        if body["model"] == "fake-medium" and '"plan"' in content:
            thin = json.loads(content)
            thin["plan"], thin["not_allowed"] = thin["plan"][:1], []
            resp["choices"][0]["message"]["content"] = json.dumps(thin)
        return status, resp, headers

    fake.handle = handle
    rt = build_runtime(transport=fake.transport())
    res = asyncio.run(rt.pipeline.run("A broker wants to offer API trading to retail clients."))
    assert res.report.escalated and "1 claims left" in res.report.escalated
    assert [c.model for c in res.usage.calls if c.step == "draft"] == ["fake-medium", "fake-large"]
    assert len(res.answer["plan"]) + len(res.answer["not_allowed"]) >= 3
