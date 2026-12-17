"""Build the shared objects (corpus, ledger, router, pipeline) from configuration."""
from __future__ import annotations

import os
from dataclasses import dataclass

import httpx

from .config import cache_dir, env_float, load_models, load_pipeline_settings, load_selection
from .corpus import Corpus, get_corpus
from .llm.limits import CostLedger
from .llm.router import ResponseCache, Router
from .pipeline import Pipeline


@dataclass
class Runtime:
    corpus: Corpus
    ledger: CostLedger
    router: Router
    pipeline: Pipeline
    default_request_cap: float | None

    async def aclose(self) -> None:
        await self.router.aclose()


def build_runtime(*, use_cache: bool = False, total_budget: float | None = None, transport: httpx.AsyncBaseTransport | None = None,
                  models_file=None, selected_file=None) -> Runtime:
    models = load_models(models_file)
    selection = load_selection(models, selected_file)
    settings = load_pipeline_settings()
    if total_budget is None:
        total_budget = env_float("PLANNER_TOTAL_BUDGET_USD", None)
    ledger = CostLedger(total_budget)
    router = Router(
        models,
        ledger,
        max_retries=int(os.environ.get("PLANNER_MAX_RETRIES", "3")),
        backoff_base_s=float(os.environ.get("PLANNER_BACKOFF_BASE_S", "0.5")),
        cache=ResponseCache(cache_dir() / "llm") if use_cache else None,
        transport=transport,
    )
    corpus = get_corpus()
    pipeline = Pipeline(corpus, router, models, selection, settings)
    return Runtime(corpus, ledger, router, pipeline, env_float("PLANNER_MAX_COST_PER_REQUEST_USD", 0.50))
