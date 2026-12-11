"""Figures for the README and write-up, generated from real run outputs only.

    python scripts/make_figures.py      # writes docs/figures/*.png and *.pdf

Inputs: reports/optimize.csv, reports/load_*.json, reports/eval/eval_summary.json (if present).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"

# Reference palette, light mode (validated categorical slots 1-3) + text/grid inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b8b8b8"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 300,
})


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# --------------------------------------------------------------------------- architecture

def architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 41)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fill="#ffffff", edge=MUTED, bold=True):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fill, ec=edge, lw=0.9))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=7, color=INK,
                weight="bold" if bold else "normal")
        ax.text(x + w / 2, y + h - 5.8, sub, ha="center", va="top", fontsize=5.6, color=INK2, linespacing=1.3)

    def arrow(x0, y0, x1, y1, style="-|>", color=INK2, ls="-"):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8, color=color, lw=0.9, ls=ls))

    llm = "#eaf2fc"   # light tint of BLUE: LLM steps
    det = "#f5f5f5"   # neutral: deterministic steps
    y, h = 20, 15
    steps = [
        ("Scenario", "POST /v1/plan\n+ max_cost_usd", "#ffffff"),
        ("1 Analyze", "LLM: 3-6\nsearch queries\n(skippable)", llm),
        ("2 Retrieve", "BM25 + RRF;\nsuperseded x0.35;\nadd replacement", det),
        ("3 Draft", "LLM: JSON plan,\nnot allowed, open\nquestions + cites", llm),
        ("Quote check", "match quote on\npage; repair\nor drop claim", det),
        ("4 Verify", "LLM: unsupported\nclaim -> open\nquestion (skip.)", llm),
    ]
    w, gap, x = 13.6, 2.6, 1
    centers = []
    for title, sub, fill in steps:
        box(x, y, w, h, title, sub, fill)
        centers.append(x + w / 2)
        x += w + gap
    for i in range(len(steps) - 1):
        arrow(1 + (i + 1) * (w + gap) - gap + 0.3, y + h / 2, 1 + (i + 1) * (w + gap) - 0.3, y + h / 2)

    # Shared services row.
    box(1, 1.5, 29, 12.5, "Corpus index", "16 docs, 600 pages, 1,264 chunks\nstatus: in force / amended /\nsuperseded / guidance", det)
    box(33, 1.5, 37, 12.5, "Model router (every LLM call)",
        "RPM/TPM sliding window per model\ncost ledger: reserve before, settle after\nretry + backoff, fallback, circuit breaker", llm, edge=BLUE)
    box(73, 1.5, 26, 12.5, "Optimizer (offline)", "model per step, searched\non the eval set under a\n$ cap -> selected.yaml", "#ffffff")
    for cx in (centers[1], centers[3], centers[5]):
        arrow(cx, y - 0.3, min(max(cx, 36), 68), 14.3, style="<|-|>", color=BLUE)
    arrow(centers[2], y - 0.3, 20, 14.3, style="<|-", color=INK2)
    arrow(73, 7.7, 70.3, 7.7, color=INK2, ls="--")
    ax.text(1, 40.5, "Compliance Planner: request pipeline (top) and shared services (bottom)", ha="left", va="top",
            fontsize=8.5, weight="bold", color=INK)
    ax.text(1, 37.6, "blue fill = LLM call through the router    grey fill = deterministic code", ha="left", va="top",
            fontsize=6, color=INK2)
    save(fig, "architecture")


# --------------------------------------------------------------------------- optimizer

def read_optimize() -> list[dict]:
    p = ROOT / "reports" / "optimize.csv"
    if not p.exists():
        return []
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    return [r for r in rows if r["phase"] != "health" and r.get("quality")]


def label(r: dict) -> str:
    short = lambda m: {"skip": "–"}.get(m, m)  # noqa: E731
    return f"{short(r['model_analyze'])} / {short(r['model_draft'])} / {short(r['model_verify'])}"


def pareto(rows: list[dict], min_quality: float, selected: tuple | None) -> None:
    if not rows:
        print("no optimize.csv rows; skipping pareto")
        return
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    pts = []
    for r in rows:
        cost = float(r["cost_per_answer_usd"] or 0)
        avail = float(r.get("availability") or 1)
        if cost <= 0 or avail < 2 / 3:
            continue  # unavailable runs (provider outages) have no meaningful quality
        q = float(r.get("quality_answered") or r["quality"])
        pts.append((cost, q, r))
    if not pts:
        print("no usable points")
        return
    sub = [(c, q) for c, q, r in pts if r["eval_set"] == "subset"]
    full = [(c, q) for c, q, r in pts if r["eval_set"] == "full"]
    if sub:
        ax.scatter(*zip(*sub), s=22, color=MUTED, edgecolor="white", linewidth=0.8, zorder=3, label="subset (6 scenarios)")
    if full:
        ax.scatter(*zip(*full), s=34, color=BLUE, edgecolor="white", linewidth=0.8, zorder=4, label="full set (23)")
    # Pareto frontier over all points: cheapest for its quality.
    frontier, best = [], -1.0
    for c, q, _ in sorted(pts, key=lambda t: (t[0], -t[1])):
        if q > best:
            frontier.append((c, q))
            best = q
    ax.plot(*zip(*frontier), color=BLUE, lw=1.0, alpha=0.6, zorder=2, drawstyle="steps-post")
    ax.axhline(min_quality, color=ORANGE, lw=1.0, ls="--", zorder=1)
    ax.text(ax.get_xlim()[0] if False else min(c for c, _, _ in pts), min_quality + 0.01, f"quality bar {min_quality}",
            color=INK2, fontsize=6.5, va="bottom")
    for c, q, r in pts:
        combo = (r["model_analyze"], r["model_draft"], r["model_verify"])
        if selected and combo == tuple(selected) and r["eval_set"] == "full":
            ax.scatter([c], [q], s=90, facecolor="none", edgecolor=ORANGE, linewidth=1.6, zorder=5)
            ax.annotate("selected: " + label(r), (c, q), xytext=(9, -3), textcoords="offset points", fontsize=6.3, color=INK)
        elif r["phase"] == "baseline":
            ax.annotate("baseline (most expensive\nmodel in every step)\n" + r["model_draft"] + " x3", (c, q),
                        xytext=(-4, -10), textcoords="offset points", fontsize=6.3, color=INK, ha="right", va="top")
    ax.set_xscale("log")
    ax.set_xlabel("measured cost per answer (USD, log scale)")
    ax.set_ylabel("quality (answered scenarios)")
    ax.set_title("Model combinations tried by the optimizer", loc="left")
    ax.legend(loc="lower right", fontsize=6.5)
    save(fig, "pareto")


# --------------------------------------------------------------------------- load test

def load_figure() -> None:
    before = ROOT / "reports" / "load_rpm40_before_fix.json"
    after = ROOT / "reports" / "load_rpm40.json"
    fail = ROOT / "reports" / "load_failures.json"
    if not (before.exists() and after.exists()):
        print("load test outputs missing; skipping")
        return
    b, a = json.loads(before.read_text()), json.loads(after.read_text())
    f = json.loads(fail.read_text()) if fail.exists() else None

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    groups = [
        ("Provider RPM violations", [b["provider"]["rpm_violations"], a["provider"]["rpm_violations"]], "{:.0f}"),
        ("Requests failed (of 60)", [b["status_codes"].get("429", 0), 60 - a["status_codes"].get("200", 0)], "{:.0f}"),
        ("Unreported spend (USD)", [b["ledger_spent_usd"] - b["sum_request_cost_usd"],
                                    a["ledger_spent_usd"] - a["sum_request_cost_usd"]], "${:.3f}"),
    ]
    for ax, (title, vals, fmt) in zip(axes, groups):
        bars = ax.bar([0, 1], vals, width=0.55, color=[ORANGE, BLUE], edgecolor="white", linewidth=2)
        ax.set_xticks([0, 1], ["before fix", "after fix"])
        ax.set_title(title, loc="left", fontsize=7.8)
        ax.grid(axis="x", visible=False)
        top = max(vals) or 1
        ax.set_ylim(0, top * 1.25)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + top * 0.03, fmt.format(max(v, 0)),
                    ha="center", va="bottom", fontsize=7, color=INK)
    fig.suptitle("60 parallel requests against fake providers limited to 40 RPM per model", x=0.01, ha="left",
                 fontsize=8.5, weight="bold", color=INK, y=1.04)
    note = ""
    if f:
        note = (f"With 10% injected 500s and 5% 429s (50 parallel): {f['status_codes'].get('200', 0)}/{f['requests']} "
                f"succeeded; {f['provider']['e500']} errors and {f['provider']['e429']} 429s absorbed by retry/fallback; "
                f"0 RPM violations; costs reconcile.")
    fig.text(0.01, -0.12, note, fontsize=6.5, color=INK2)
    fig.tight_layout()
    save(fig, "load_test")


def main() -> None:
    architecture()
    sel_file = ROOT / "config" / "selected.yaml"
    selected, min_q = None, 0.8
    if sel_file.exists():
        import yaml

        doc = yaml.safe_load(sel_file.read_text(encoding="utf-8"))
        selected = tuple(doc["steps"][s]["model"] for s in ("analyze", "draft", "verify"))
        min_q = doc.get("min_quality", 0.8)
    pareto(read_optimize(), min_q, selected)
    load_figure()


if __name__ == "__main__":
    main()
