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
