"""Write the real answers to the brief's 3 example scenarios as a readable report, checking every citation.

    python scripts/check_examples.py reports/real_load.json docs/EXAMPLES.md

For each claim: is the quote really on the cited page (code check, no model), and is the cited document
superseded? The report is the basis for the hand check of every point against the documents.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from planner.corpus import Corpus  # noqa: E402
from planner.verify import check_quote  # noqa: E402


def main() -> None:
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    data = json.loads(src.read_text(encoding="utf-8"))
    corpus = Corpus()
    out = ["# The brief's 3 example scenarios: real answers, every citation checked", "",
           f"Source: `{src.as_posix()}` (a real run of the service). Each quote is matched against the text of the cited "
           "page by code; ✅ = found on that page, ❌ = not found. A superseded document is flagged.", ""]
    total = bad = 0
    for i, ex in enumerate(data["examples"], start=1):
        out += [f"## Example {i}", "", f"> {ex['scenario']}", ""]
        if ex["status"] != 200:
            out += [f"**No answer:** HTTP {ex['status']} {ex.get('error')}", ""]
            continue
        models = ", ".join(f"{m['step']}: {m['model']}" for m in ex["models"])
        out += [f"Answered in {ex['s']} s by {models}; cost ${ex['usage']['cost_usd']}.", ""]
        a = ex["answer"]
        for kind, title, head, extra in (("plan", "Plan", "step", "why"), ("not_allowed", "Not allowed", "what", "alternative")):
            out += [f"### {title}", ""]
            for n, item in enumerate(a[kind], start=1):
                label = "why" if kind == "plan" else "alternative"
                out.append(f"{n}. **{item[head]}**  \n   _{label}:_ {item.get(extra, '')}")
                for c in item["citations"]:
                    total += 1
                    res = check_quote(corpus, c["document"], c["page"], c["quote"], 0.82)
                    ok = res.ok and res.page == c["page"]
                    bad += not ok
                    status = corpus.meta[c["document"]].status if c["document"] in corpus.meta else "unknown document"
                    flag = " ⚠️ superseded" if status == "superseded" else ""
                    out.append(f"   - {'✅' if ok else '❌'} `{c['document']}` p.{c['page']}{flag}: \"{c['quote']}\"")
            out.append("")
        out += ["### Open questions", ""]
        out += [f"- **{q['question']}** {q.get('why_unclear', '')}" for q in a["open_questions"]] or ["- none"]
        out.append("")
    out.insert(4, f"**Citations checked: {total}, found on the cited page: {total - bad}.**\n")
    dst.write_text("\n".join(out), encoding="utf-8")
    print(f"{total} citations, {bad} not found -> {dst}")


if __name__ == "__main__":
    main()
