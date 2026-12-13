"""Reviewers bring their own models.yaml; our committed selected.yaml names models they do not have."""
import pytest

from planner.config import ROOT, load_models, load_selection
from planner.server import _name_relied_on

ENTRY = """
  - id: {id}
    api: openai
    base_url: http://x/v1
    api_key_env: K
    model: m
    price_per_million_tokens: {{input: {price}, output: {price}}}
    limits: {{requests_per_minute: 60, tokens_per_minute: 100000}}
"""


def models(tmp_path, text):
    f = tmp_path / "models.yaml"
    f.write_text("models:" + text, encoding="utf-8")
    return load_models(f)


def test_committed_selection_loads_with_entirely_different_models(tmp_path):
    m = models(tmp_path, ENTRY.format(id="big", price=9) + ENTRY.format(id="small", price=1))
    sel = load_selection(m, ROOT / "config" / "selected.yaml")
    assert sel["draft"].chain == ["small", "big"]
    assert sel["analyze"].model == "skip"  # a step that was switched off stays off


def test_missing_selected_model_is_replaced_by_its_surviving_fallback(tmp_path):
    m = models(tmp_path, ENTRY.format(id="a", price=1) + ENTRY.format(id="b", price=2))
    f = tmp_path / "selected.yaml"
    f.write_text("steps: {draft: {model: gone, fallbacks: [b, gone2]}}", encoding="utf-8")
    assert load_selection(m, f)["draft"].model == "b"


def test_default_respects_roles(tmp_path):
    m = models(tmp_path, ENTRY.format(id="cheap", price=1) + "    roles: [judge]\n" + ENTRY.format(id="b", price=2))
    assert load_selection(m, tmp_path / "none.yaml")["draft"].chain == ["b"]


@pytest.mark.parametrize("line", ["    price_per_million_tokens: {input: 1, output: 1}\n",
                                  "    limits: {requests_per_minute: 60, tokens_per_minute: 100000}\n"])
def test_model_without_price_or_limits_is_refused(tmp_path, line):
    text = ENTRY.format(id="a", price=1)
    assert line in text
    with pytest.raises(ValueError, match="model a: missing"):
        models(tmp_path, text.replace(line, ""))


def test_winning_document_is_named_in_the_step_that_cites_it():
    plan = [{"step": "s", "why": "Because.", "citations": [{"document": "11.pdf", "page": 1, "quote": "q"}]}]
    out = _name_relied_on({"plan": plan, "documents_relied_on": [
        {"document": "11.pdf", "instead_of": "10.pdf", "reason": "11 replaces 10."}]})
    assert out[0]["why"] == "Because. [Relied on 11.pdf, not 10.pdf: 11 replaces 10.]"
    assert plan[0]["why"] == "Because."
