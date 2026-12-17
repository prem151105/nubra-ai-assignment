"""Configuration loading.

Everything that changes between deployments lives in YAML or environment
variables, never in code:

* ``config/models.yaml``   - the model registry (any OpenAI-compatible or
  Anthropic Messages endpoint). Adding or swapping a model is an edit here.
* ``config/pipeline.yaml`` - pipeline knobs (retrieval depth, token limits...).
* ``config/selected.yaml`` - written by ``optimize``: which model runs each step,
  plus the fallback order.
* environment              - API keys, budgets, file locations.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("planner.config")


def load_env_file(path: Path | None = None) -> None:
    """Read KEY=value lines from .env (repo root) into the environment, never overriding
    variables that are already set. Docker Compose passes .env itself; this makes the
    same file work for `python -m planner ...` outside Docker."""
    path = path or Path(os.environ.get("PLANNER_ENV_FILE", ROOT / ".env"))
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.removeprefix("export ").strip()
        value = value.split(" #", 1)[0].strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


load_env_file()

# Pipeline steps that call an LLM. "retrieve" is deterministic and has no model.
LLM_STEPS = ("analyze", "draft", "verify")
# Steps that may be switched off entirely (the optimizer treats "skip" as a model choice).
SKIPPABLE_STEPS = ("analyze", "verify")
SKIP = "skip"


def _env_path(name: str, default: Path) -> Path:
    v = os.environ.get(name)
    return Path(v) if v else default


@dataclass(frozen=True)
class Price:
    input: float  # USD per 1M input tokens
    output: float  # USD per 1M output tokens

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input + output_tokens * self.output) / 1_000_000


@dataclass(frozen=True)
class Limits:
    requests_per_minute: int = 60
    tokens_per_minute: int = 100_000
    # Optional: calls in flight at once. Some free tiers reject bursts well below their RPM.
    max_concurrent: int | None = None


@dataclass(frozen=True)
class ModelConfig:
    id: str
    api: str  # "openai" | "anthropic"
    base_url: str
    api_key_env: str  # one env var name; see api_key_envs for spares
    model: str
    price: Price
    limits: Limits
    timeout_s: float = 180.0  # a full draft from a slow model can take minutes
    max_output_tokens: int = 4096
    # Free-form provider extras passed straight into the request body (e.g. temperature).
    extra_body: dict[str, Any] = field(default_factory=dict)
    # Steps this model may be used for (analyze / draft / verify / judge). Empty = all.
    # E.g. a model whose context or TPM limit cannot hold the ~6k-token draft prompt.
    roles: tuple[str, ...] = ()
    # api_key_env may list several variables; a key that is rejected or out of quota is
    # replaced by the next one before the router falls back to another model.
    api_key_envs: tuple[str, ...] = ()

    def can(self, role: str) -> bool:
        return not self.roles or role in self.roles

    @property
    def key_envs(self) -> tuple[str, ...]:
        return self.api_key_envs or ((self.api_key_env,) if self.api_key_env else ())

    @property
    def api_keys(self) -> list[str]:
        """Keys that are set, in configured order. Empty for a keyless endpoint (e.g. local Ollama)."""
        return [os.environ[e] for e in self.key_envs if os.environ.get(e)]

    @property
    def needs_key(self) -> bool:
        return bool(self.key_envs)

    @property
    def api_key(self) -> str | None:
        keys = self.api_keys
        return keys[0] if keys else None


def _parse_model(raw: dict[str, Any]) -> ModelConfig:
    missing = [k for k in ("id", "api", "base_url", "api_key_env", "model") if k not in raw]
    if missing:
        raise ValueError(f"model entry {raw.get('id', raw)!r} is missing {missing}")
    from .llm.adapters import ADAPTERS  # here, not at import time: adapters import config types

    api = str(raw["api"]).lower()
    if api not in ADAPTERS:
        raise ValueError(f"model {raw['id']}: api must be one of {sorted(ADAPTERS)}, got {api!r}")
    # No defaults here: a model without a price would look free and slip past every cost cap.
    p = raw.get("price_per_million_tokens") or {}
    lim = raw.get("limits") or {}
    missing = [f"price_per_million_tokens.{k}" for k in ("input", "output") if p.get(k) is None]
    missing += [f"limits.{k}" for k in ("requests_per_minute", "tokens_per_minute") if lim.get(k) is None]
    if missing:
        raise ValueError(f"model {raw['id']}: missing {missing}")
    if min(float(p["input"]), float(p["output"])) < 0 or min(int(v) for v in lim.values() if v is not None) <= 0:
        raise ValueError(f"model {raw['id']}: prices must be >= 0 and limits > 0")
    envs = raw["api_key_env"]
    envs = [str(e) for e in envs] if isinstance(envs, list) else ([str(envs)] if envs else [])
    return ModelConfig(
        id=str(raw["id"]),
        api=api,
        base_url=str(raw["base_url"]).rstrip("/"),
        api_key_env=envs[0] if envs else "",
        api_key_envs=tuple(envs),
        model=str(raw["model"]),
        price=Price(float(p["input"]), float(p["output"])),
        limits=Limits(
            int(lim["requests_per_minute"]),
            int(lim["tokens_per_minute"]),
            int(lim["max_concurrent"]) if lim.get("max_concurrent") else None,
        ),
        timeout_s=float(raw.get("timeout_s", 180.0)),
        max_output_tokens=int(raw.get("max_output_tokens", 4096)),
        extra_body=dict(raw.get("extra_body") or {}),
        roles=_parse_roles(raw),
    )


def _parse_roles(raw: dict[str, Any]) -> tuple[str, ...]:
    roles = tuple(str(r) for r in (raw.get("roles") or ()))
    bad = [r for r in roles if r not in ("analyze", "draft", "verify", "judge")]
    if bad:
        raise ValueError(f"model {raw['id']}: unknown roles {bad}")
    return roles


def load_models(path: Path | None = None) -> dict[str, ModelConfig]:
    path = path or _env_path("PLANNER_MODELS_FILE", ROOT / "config" / "models.yaml")
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    models = [_parse_model(m) for m in data.get("models", [])]
    if not models:
        raise ValueError(f"no models configured in {path}")
    ids = [m.id for m in models]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate model ids in {path}: {sorted(dupes)}")
    return {m.id: m for m in models}


@dataclass
class StepSelection:
    """Primary model for a step plus the ordered fallbacks tried on provider failure."""

    model: str
    fallbacks: list[str] = field(default_factory=list)

    @property
    def chain(self) -> list[str]:
        return [self.model, *[f for f in self.fallbacks if f != self.model]]


def load_selection(models: dict[str, ModelConfig], path: Path | None = None) -> dict[str, StepSelection]:
    """Read config/selected.yaml. Models it names that are no longer in models.yaml are
    ignored, so swapping the model list never stops the service or ``optimize``. A step with
    nothing left uses the cheapest model allowed in that role, the others as fallback."""
    path = path or _env_path("PLANNER_SELECTED_FILE", ROOT / "config" / "selected.yaml")
    by_price = sorted(models.values(), key=lambda m: m.price.input + m.price.output)
    sel: dict[str, StepSelection] = {}
    raw: dict[str, Any] = {}
    if Path(path).exists():
        raw = (yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).get("steps", {})
    for step in LLM_STEPS:
        default_chain = [m.id for m in by_price if m.can(step)]
        if not default_chain:
            raise ValueError(f"models.yaml: no model may be used for step {step!r} (check 'roles')")
        entry = raw.get(step)
        if entry is None:
            sel[step] = StepSelection(default_chain[0], default_chain[1:])
            continue
        if isinstance(entry, str):
            entry = {"model": entry}
        model = str(entry["model"])
        fallbacks = [str(f) for f in entry.get("fallbacks", [])]
        fallbacks = [f for f in fallbacks if f in models]
        if model != SKIP and model not in models:
            usable = fallbacks or default_chain
            log.warning("selected.yaml: step %s uses %r, which is not in models.yaml; using %r. "
                        "Run `python -m planner optimize` to choose for the current models.", step, model, usable[0])
            model, fallbacks = usable[0], usable[1:]
        if model != SKIP and not fallbacks:
            fallbacks = [m for m in default_chain if m != model]
        sel[step] = StepSelection(model, fallbacks)
    return sel


def load_pipeline_settings(path: Path | None = None) -> dict[str, Any]:
    path = path or _env_path("PLANNER_PIPELINE_FILE", ROOT / "config" / "pipeline.yaml")
    defaults: dict[str, Any] = {
        "retrieval": {"top_k_per_query": 8, "max_chunks": 14, "superseded_weight": 0.35, "guidance_weight": 0.8},
        "analyze": {"max_tokens": 600, "max_queries": 6},
        "draft": {"max_tokens": 3000},
        "verify": {"max_tokens": 1500},
        "quote_match_threshold": 0.82,
    }
    if Path(path).exists():
        user = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(defaults.get(k), dict):
                defaults[k].update(v)
            else:
                defaults[k] = v
    return defaults


def env_float(name: str, default: float | None) -> float | None:
    v = os.environ.get(name)
    if v is None or v.strip() == "":
        return default
    return float(v)


def documents_dir() -> Path:
    return _env_path("PLANNER_DOCS_DIR", ROOT / "data" / "documents")


def index_path() -> Path:
    return _env_path("PLANNER_INDEX_FILE", ROOT / "data" / "index" / "chunks.jsonl")


def cache_dir() -> Path:
    return _env_path("PLANNER_CACHE_DIR", ROOT / ".cache")
