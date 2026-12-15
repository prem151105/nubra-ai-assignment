import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

os.environ.setdefault("PLANNER_MODELS_FILE", str(ROOT / "config" / "models.fake.yaml"))
os.environ.setdefault("PLANNER_SELECTED_FILE", str(ROOT / "tests" / "selected.test.yaml"))
os.environ.setdefault("PLANNER_BACKOFF_BASE_S", "0.01")
os.environ.setdefault("PLANNER_ENV_FILE", str(ROOT / "tests" / "no-such.env"))  # keep a developer's .env out of tests

from planner.config import Limits, ModelConfig, Price  # noqa: E402


def make_model(mid: str, *, price=(1.0, 2.0), rpm=6000, tpm=10_000_000, timeout=5.0, key_env="", api="openai",
               key_envs=(), max_concurrent=None) -> ModelConfig:
    return ModelConfig(id=mid, api=api, base_url=f"http://{mid}.test/v1", api_key_env=key_env, model=mid,
                       price=Price(*price), limits=Limits(rpm, tpm, max_concurrent), timeout_s=timeout,
                       api_key_envs=tuple(key_envs))


@pytest.fixture
def two_models():
    return {"a": make_model("a"), "b": make_model("b", price=(2.0, 4.0))}
