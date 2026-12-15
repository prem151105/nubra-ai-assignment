"""System prompts for the three LLM steps, kept as text files next to this module.

Edit ``analyze.txt``, ``draft.txt`` or ``verify.txt`` to change a prompt without touching code;
set ``PLANNER_PROMPTS_DIR`` to load a different set (e.g. to A/B a prompt with ``eval``).
"""
from __future__ import annotations

import os
from pathlib import Path

PROMPTS_DIR = Path(os.environ.get("PLANNER_PROMPTS_DIR", Path(__file__).parent))


def load(name: str) -> str:
    # Normalise line endings: a Windows checkout may turn LF into CRLF.
    return (PROMPTS_DIR / f"{name}.txt").read_text(encoding="utf-8").replace("\r\n", "\n")


ANALYZE_SYSTEM = load("analyze")
DRAFT_SYSTEM = load("draft")
VERIFY_SYSTEM = load("verify")
