"""The search itself, with measured quality replaced by a table."""
import asyncio
from pathlib import Path
from types import SimpleNamespace

from planner.config import SKIP, load_models
from planner.optimize import MAX_MISSES, Optimizer

ROOT = Path(__file__).resolve().parents[1]


def run_search(quality, tmp_path):
    """quality(combo) -> score; returns (selected combo, combos run in the search phase)."""
    all_models = load_models(ROOT / "config" / "models.fake.yaml")
    ledger = SimpleNamespace(spent=0.0, reserved=0.0)
    scenarios = [{"id": f"s{i}", "category": ["plan"]} for i in range(8)]
    opt = Optimizer(SimpleNamespace(ledger=ledger), all_models, scenarios, min_quality=0.8, budget_usd=5,
                    judge=[next(iter(all_models))], subset_size=3, concurrency=1, baseline=False,
                    report_path=tmp_path / "o.csv", selected_path=tmp_path / "s.yaml")
    searched = []

    async def healthy():
        return None

    async def run_combo(combo, phase, scenarios):
        if phase in ("search", "confirm"):
            searched.append((phase, combo))
        q = quality(combo)
        return SimpleNamespace(quality=q, quality_answered=q, errors=0)

    opt.health_check, opt.run_combo, opt.finish = healthy, run_combo, lambda best: best
    return asyncio.run(opt._search()), searched, opt


def test_weak_cheap_drafter_is_given_up_and_a_passing_one_selected(tmp_path):
    models = load_models(ROOT / "config" / "models.fake.yaml")
    cheap = min(models, key=lambda m: models[m].price.input + 4 * models[m].price.output)

    def quality(combo):
        # Screens just close enough to survive pruning, then misses with every helper.
        if combo[1] == cheap:
            return 0.78 if combo[0] == combo[2] == SKIP else 0.6
        return 0.9

    best, searched, opt = run_search(quality, tmp_path)
    tries = [c for phase, c in searched if phase == "search" and c[1] == cheap]
    assert best is not None and best[1] != cheap
    assert len(tries) <= MAX_MISSES + 1  # the bare drafter (a near miss) plus four clear misses


def test_costly_model_cannot_stop_the_search_or_be_picked(tmp_path, monkeypatch):
    """Reviewers' point 4: cheap and costly models together, $5: optimize must finish and pick the
    cheapest setup that passes. A costly evaluation that does not fit is skipped, not fatal."""
    import planner.optimize as opt_mod
    from planner.config import Limits, ModelConfig, Price

    def model(mid, price):
        return ModelConfig(id=mid, api="openai", base_url="http://x/v1", api_key_env="", model=mid,
                           price=Price(price, price * 5), limits=Limits(600, 10_000_000))

    models = {"cheap": model("cheap", 0.1), "mid": model("mid", 1.0), "costly": model("costly", 75.0)}
    ledger = SimpleNamespace(spent=0.0, reserved=0.0)
    scenarios = [{"id": f"s{i}", "category": ["plan"]} for i in range(23)]
    opt = Optimizer(SimpleNamespace(ledger=ledger), models, scenarios, min_quality=0.8, budget_usd=5,
                    judge=["mid"], subset_size=6, concurrency=1, baseline=True,
                    report_path=tmp_path / "o.csv", selected_path=tmp_path / "s.yaml")
    quality = {"cheap": 0.9, "mid": 0.9, "costly": 0.95}

    async def fake_evaluate(rt, scen, selection, **kw):
        draft = selection["draft"].model
        per = opt.est_cost(tuple(s.model for s in selection.values()))
        ledger.spent += per * len(scen)
        q = quality[draft]
        return SimpleNamespace(quality=q, quality_answered=q, availability=1.0, accuracy=q, hallucination_rate=0.0,
                               cost_per_answer=per, errors=0, runs=[], summary=lambda: {"quality": q})

    async def healthy():
        return None

    monkeypatch.setattr(opt_mod, "evaluate", fake_evaluate)
    opt.health_check = healthy
    doc = asyncio.run(opt._search())
    assert doc["steps"]["draft"]["model"] == "cheap" and doc["meets_quality_bar"]
    assert ledger.spent <= 5
    assert doc["search"]["skipped_for_budget"] >= 1  # the costly baseline did not fit and was skipped


def test_fallbacks_rank_unreliable_models_lower(tmp_path):
    """A model that often fails (e.g. provider 503s) must not be the first fallback just because the
    answers it did give scored well."""
    from planner.config import Limits, ModelConfig, Price

    def model(mid):
        return ModelConfig(id=mid, api="openai", base_url="http://x/v1", api_key_env="", model=mid,
                           price=Price(1, 1), limits=Limits(600, 10_000_000))

    models = {m: model(m) for m in ("main", "flaky", "steady")}
    opt = Optimizer(SimpleNamespace(ledger=SimpleNamespace(spent=0.0, reserved=0.0)), models,
                    [{"id": "s", "category": ["plan"]}], min_quality=0.8, budget_usd=5, judge=["main"], subset_size=1,
                    concurrency=1, baseline=False, report_path=tmp_path / "o.csv", selected_path=tmp_path / "s.yaml")
    r = lambda q, qa: SimpleNamespace(quality=q, quality_answered=qa, summary=lambda: {})  # noqa: E731
    opt.results = {(SKIP, "flaky", SKIP): {"subset": r(0.30, 0.95)}, (SKIP, "steady", SKIP): {"subset": r(0.75, 0.75)},
                   (SKIP, "main", SKIP): {"subset": r(0.9, 0.9)}}
    doc = opt.finish((SKIP, "main", SKIP))
    assert doc["steps"]["draft"]["fallbacks"][:2] == ["steady", "flaky"]
