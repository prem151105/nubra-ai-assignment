"""OCR every PDF page once and keep the pages where the text layer is missing words.

Some PDFs show text that a text extractor cannot see (document 03 loses parts of rules C.3, C.4
and I.h). This script finds suspect pages cheaply (visible ink with no text behind it, or almost no text),
reads only those with RapidOCR (ONNX, CPU, no system packages), and writes the lines the text layer
lacks to data/ocr_lines.json, which `ingest` merges in. OCR is slow (~15 s a page), so the result is
committed and neither ingest nor Docker needs the OCR package.

    pip install -r requirements-dev.txt
    python scripts/ocr_scan.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fitz  # noqa: E402
import numpy as np  # noqa: E402
from rapidfuzz import fuzz  # noqa: E402
from rapidocr_onnxruntime import RapidOCR  # noqa: E402

from planner.config import documents_dir  # noqa: E402
from planner.corpus import _squash, load_doc_meta  # noqa: E402

RAW = ROOT / ".cache" / "ocr_raw.jsonl"


def hidden_ink(page) -> int:
    """Dark pixels in the body of the page that no extracted word covers."""
    z = 100 / 72
    pix = page.get_pixmap(dpi=100, colorspace=fitz.csGRAY)
    ink = (np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width) < 140).copy()
    for w in page.get_text("words"):
        x0, y0, x1, y1 = (int(v * z) for v in w[:4])
        ink[max(0, y0 - 2):y1 + 3, max(0, x0 - 3):x1 + 4] = False
    h = ink.shape[0]
    ink[: int(h * 0.09)] = False
    ink[int(h * 0.94):] = False
    ink[ink.mean(axis=1) > 0.35] = False  # table rules
    ink[:, ink.mean(axis=0) > 0.2] = False
    return int(ink.sum())


def suspects(doc) -> set[int]:
    inks = {i: hidden_ink(p) for i, p in enumerate(doc, 1)}
    base = min(inks.values())  # logo or watermark present on every page
    return {i for i, n in inks.items() if n - base > 1000 or len(doc[i - 1].get_text("words")) < 40}


def main() -> None:
    RAW.parent.mkdir(exist_ok=True)
    done = set()
    if RAW.exists():
        done = {(r["document"], r["page"]) for r in map(json.loads, RAW.read_text(encoding="utf-8").splitlines())}
    ocr = RapidOCR()
    meta = load_doc_meta()
    with RAW.open("a", encoding="utf-8") as out:
        for path in sorted(documents_dir().glob("*.pdf")):
            if meta[path.name].status == "superseded":
                continue
            with fitz.open(path) as doc:
                todo = suspects(doc)
                print(path.name, "suspect pages:", sorted(todo), flush=True)
                for i, page in enumerate(doc, 1):
                    if i not in todo or (path.name, i) in done:
                        continue
                    pix = page.get_pixmap(dpi=150)
                    img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
                    res, _ = ocr(img[:, :, ::-1].copy())
                    k = 72 / 150
                    lines = [{"bbox": [round(float(v) * k, 1) for v in (b[0][0], b[0][1], b[2][0], b[2][1])],
                              "text": t, "conf": round(float(c), 3)} for b, t, c in (res or [])]
                    out.write(json.dumps({"document": path.name, "page": i, "lines": lines}, ensure_ascii=False) + "\n")
                    out.flush()
    write_missing()


def write_missing() -> None:
    """Keep only OCR lines that the (strike-free) text layer lacks, and save them for ingest."""
    meta = load_doc_meta()
    out = []
    for rec in sorted(map(json.loads, RAW.read_text(encoding="utf-8").splitlines()), key=lambda r: (r["document"], r["page"])):
        if meta[rec["document"]].redline:  # only flowchart labels are missing there, and OCR garbles them
            continue
        with fitz.open(documents_dir() / rec["document"]) as doc:
            page = doc[rec["page"] - 1]
            have = _squash(page.get_text())  # includes struck text, so deletions are never re-added
            height = page.rect.height
        for ln in rec["lines"]:
            t = _squash(ln["text"])
            in_body = 0.09 * height < ln["bbox"][1] < 0.93 * height
            if t == _squash("National Stock Exchange of India Limited"):  # letterhead
                continue
            if len(t) < 12 or ln["conf"] < 0.85 or not in_body or t in have:
                continue
            if fuzz.partial_ratio(t, have) >= 85:
                continue
            out.append({"document": rec["document"], "page": rec["page"], "bbox": ln["bbox"], "text": ln["text"].strip()})
    (ROOT / "data" / "ocr_lines.json").write_text(
        "[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n]\n", encoding="utf-8")
    print(len(out), "missing lines written")


if __name__ == "__main__":
    write_missing() if "--merge-only" in sys.argv else main()
