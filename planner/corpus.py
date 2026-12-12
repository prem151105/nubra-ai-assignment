"""Document ingestion: PDF/DOCX -> page-tagged chunks with document metadata.

Design choices
--------------
* The unit of citation is (document, page), so chunks never cross a page
  boundary. Long pages are split into overlapping windows.
* Word files have no fixed pages. We number them in blocks of ~3,000
  characters (roughly one printed page) and flag ``page_estimated``.
* Tracked-changes PDFs (``redline: true`` in config/documents.yaml) show deleted
  words struck through. A text extractor returns them as normal text, so we drop
  every character that a strike line crosses.
* Consolidated regulations quote the replaced wording in footnotes ("Prior to its
  substitution, it read as under ..."). We keep the note that says what changed and
  when, and drop the old wording so it can never be cited as the current rule.
* Some PDFs show sentences that have no text behind them (document 03). Those
  lines were read once with OCR (scripts/ocr_scan.py) and are merged back in
  from data/ocr_lines.json at their position on the page.
* We keep both the raw page text (for quote verification) and a normalised
  form (for search).
"""
from __future__ import annotations

import json
import os
import re
import unicodedata
from dataclasses import asdict, dataclass, replace
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from .config import ROOT, documents_dir, index_path

DOCX_CHARS_PER_PAGE = 3000
CHUNK_CHARS = 1400
CHUNK_OVERLAP = 300


@dataclass
class DocMeta:
    file: str
    issuer: str
    date: str
    title: str
    status: str  # in_force | superseded | amended | guidance
    superseded_by: str | None = None
    amended_by: list[str] | None = None
    note: str | None = None
    redline: bool = False
    footnote_size: float | None = None  # font size of footnotes; set where they quote repealed text
    # {page of this document: [{"document": amending file, "page": n}, ...]}
    amended_pages: dict[int, list[dict[str, Any]]] | None = None

    @property
    def short(self) -> str:
        return self.file.split("_")[0]


@dataclass
class Chunk:
    id: str
    document: str
    page: int
    text: str
    page_estimated: bool = False


def clean_text(t: str) -> str:
    t = unicodedata.normalize("NFKC", t)
    t = t.replace("­", "")  # soft hyphen
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)  # words split across lines
    t = re.sub(r"[ \t ]+", " ", t)
    t = re.sub(r"\s*\n\s*", "\n", t)
    return t.strip()


def load_doc_meta(path: Path | None = None) -> dict[str, DocMeta]:
    path = path or ROOT / "config" / "documents.yaml"
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["documents"]
    out: dict[str, DocMeta] = {}
    for d in raw:
        out[d["file"]] = DocMeta(
            file=d["file"],
            issuer=d.get("issuer", ""),
            date=str(d.get("date", "")),
            title=d.get("title", d["file"]),
            status=d.get("status", "in_force"),
            superseded_by=d.get("superseded_by"),
            amended_by=d.get("amended_by"),
            note=d.get("note"),
            redline=bool(d.get("redline", False)),
            footnote_size=d.get("footnote_size"),
            amended_pages={int(k): v for k, v in (d.get("amended_pages") or {}).items()} or None,
        )
    return out


def as_of_date() -> str:
    """The day the answer must be right for (ISO date). Default: today."""
    raw = os.environ.get("AS_OF_DATE", "").strip()
    if not raw:
        return date.today().isoformat()
    try:
        return date.fromisoformat(raw).isoformat()
    except ValueError as e:
        raise ValueError(f"AS_OF_DATE must look like 2026-12-08, got {raw!r}") from e


def meta_as_of(meta: dict[str, DocMeta], day: str) -> dict[str, DocMeta]:
    """Document relations as they stood on ``day``: a later document can neither be used
    nor replace or amend anything yet."""
    known = {f for f, m in meta.items() if not m.date or m.date <= day}
    out: dict[str, DocMeta] = {}
    for f, m in meta.items():
        if f not in known:
            out[f] = replace(m, status="not_yet_issued")
            continue
        status, amended_by = m.status, [a for a in m.amended_by or [] if a in known] or None
        pages = {p: [t for t in ts if t["document"] in known] for p, ts in (m.amended_pages or {}).items()}
        if (status == "superseded" and m.superseded_by not in known) or (status == "amended" and not amended_by):
            status = "in_force"
        out[f] = replace(m, status=status, amended_by=amended_by, amended_pages={p: t for p, t in pages.items() if t} or None)
    return out


def text_without_strikes(page) -> str:
    """Page text minus characters crossed by a strike-through line (tracked deletions)."""
    lines = [d["rect"] for d in page.get_drawings() if d["rect"].height < 1.6 and d["rect"].width > 2]
    out = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            buf = ""
            for span in line["spans"]:
                for ch in span["chars"]:
                    x0, y0, x1, y1 = ch["bbox"]
                    mid, h = (x0 + x1) / 2, y1 - y0
                    struck = any(r.x0 <= mid <= r.x1 and y0 + 0.38 * h <= (r.y0 + r.y1) / 2 <= y0 + 0.68 * h for r in lines)
                    buf += "" if struck else ch["c"]
            if buf.strip():
                out.append(buf)
    return "\n".join(out)


_NOTE_START = re.compile(r"^\s*\d{1,3}\s+(?=[A-Z\u201c(])")
_OLD_TEXT = re.compile(r"(prior to|before)\s+(its|the|such|this)?\s*(substitution|omission|amendment|deletion)", re.I)


def text_without_old_footnotes(doc, size: float) -> list[str]:
    """Text of every page, minus the repealed wording quoted in footnotes (which may run over pages)."""
    pages, dropping = [], False
    for page in doc:
        out = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text = "".join(s["text"] for s in line["spans"])
                if not text.strip():
                    continue
                if max(s["size"] for s in line["spans"] if s["text"].strip()) > size + 0.3:
                    out.append(text)  # body text
                    continue
                if _NOTE_START.match(text):
                    dropping = False
                old = _OLD_TEXT.search(text)
                if old and not dropping:
                    out.append(text[: old.start()])
                    dropping = True
                elif not dropping:
                    out.append(text)
        pages.append("\n".join(out))
    return pages


def _squash(s: str) -> str:
    # OCR confuses I, l and 1; ignore that and all punctuation when comparing.
    return re.sub(r"[il1|]", "i", re.sub(r"[^a-z0-9|]", "", s.lower()))


def merge_ocr(page, text: str, ocr_lines: list[dict[str, Any]]) -> str:
    """Insert OCR lines into the page text in reading order, replacing fragments they complete."""
    rows = []
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            t = "".join(s["text"] for s in line["spans"])
            if t.strip():
                rows.append([(line["bbox"][1] + line["bbox"][3]) / 2, line["bbox"][0], t])
    for o in ocr_lines:
        y = (o["bbox"][1] + o["bbox"][3]) / 2
        full = _squash(o["text"])
        rows = [r for r in rows if not (abs(r[0] - y) < 6 and _squash(r[2]) in full)]
        rows.append([y, o["bbox"][0], o["text"]])
    rows.sort(key=lambda r: (round(r[0] / 5), r[1]))
    return "\n".join(r[2] for r in rows)


def load_ocr_lines(path: Path | None = None) -> dict[tuple[str, int], list[dict[str, Any]]]:
    path = path or ROOT / "data" / "ocr_lines.json"
    out: dict[tuple[str, int], list[dict[str, Any]]] = {}
    if path.exists():
        for r in json.loads(path.read_text(encoding="utf-8")):
            out.setdefault((r["document"], r["page"]), []).append(r)
    return out


def extract_pages(path: Path, meta: DocMeta | None = None, ocr: dict | None = None) -> list[tuple[int, str, bool]]:
    """Return [(page_number, text, page_is_estimated)]."""
    if path.suffix.lower() == ".pdf":
        import fitz  # PyMuPDF

        pages_pdf = []
        with fitz.open(path) as doc:
            notes_cut = text_without_old_footnotes(doc, meta.footnote_size) if meta and meta.footnote_size else None
            for i, p in enumerate(doc, 1):
                if notes_cut:
                    text = notes_cut[i - 1]
                else:
                    text = text_without_strikes(p) if meta and meta.redline else p.get_text()
                extra = (ocr or {}).get((path.name, i))
                if extra:
                    text = merge_ocr(p, text, extra)
                pages_pdf.append((i, clean_text(text), False))
        return pages_pdf
    if path.suffix.lower() == ".docx":
        import docx

        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        pages: list[tuple[int, str, bool]] = []
        buf, page = "", 1
        for para in parts:
            if buf and len(buf) + len(para) > DOCX_CHARS_PER_PAGE:
                pages.append((page, clean_text(buf), True))
                buf, page = "", page + 1
            buf += para + "\n"
        if buf.strip():
            pages.append((page, clean_text(buf), True))
        return pages
    raise ValueError(f"unsupported file type: {path}")


def split_page(text: str) -> list[str]:
    if len(text) <= CHUNK_CHARS:
        return [text] if text.strip() else []
    out, start = [], 0
    while start < len(text):
        end = min(len(text), start + CHUNK_CHARS)
        # Prefer to cut at a sentence or line boundary.
        if end < len(text):
            cut = max(text.rfind(". ", start + CHUNK_CHARS // 2, end), text.rfind("\n", start + CHUNK_CHARS // 2, end))
            if cut > start:
                end = cut + 1
        out.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - CHUNK_OVERLAP, start + 1)
    return [c for c in out if c]


def build_index(docs_dir: Path | None = None, out: Path | None = None) -> dict[str, Any]:
    docs_dir = docs_dir or documents_dir()
    out = out or index_path()
    meta = load_doc_meta()
    files = sorted(p for p in docs_dir.iterdir() if p.suffix.lower() in (".pdf", ".docx"))
    unknown = [p.name for p in files if p.name not in meta]
    if unknown:
        raise ValueError(f"documents missing from config/documents.yaml: {unknown}")
    out.parent.mkdir(parents=True, exist_ok=True)
    pages_out = out.with_name("pages.jsonl")
    ocr = load_ocr_lines()
    n_chunks = n_pages = 0
    with out.open("w", encoding="utf-8") as fc, pages_out.open("w", encoding="utf-8") as fp:
        for path in files:
            for page, text, est in extract_pages(path, meta[path.name], ocr):
                n_pages += 1
                fp.write(json.dumps({"document": path.name, "page": page, "text": text}, ensure_ascii=False) + "\n")
                for i, piece in enumerate(split_page(text)):
                    c = Chunk(f"{meta[path.name].short}-p{page}-{i}", path.name, page, piece, est)
                    fc.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
                    n_chunks += 1
    return {"documents": len(files), "pages": n_pages, "chunks": n_chunks, "index": str(out)}


class Corpus:
    """In-memory view of the index: chunks, full page texts and document metadata."""

    def __init__(self, index_file: Path | None = None, as_of: str | None = None):
        index_file = index_file or index_path()
        self.index_file = index_file
        if not index_file.exists():
            build_index(out=index_file)
        self.as_of = as_of or as_of_date()
        self.meta = meta_as_of(load_doc_meta(), self.as_of)
        self.chunks: list[Chunk] = [
            Chunk(**json.loads(line)) for line in index_file.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
        self.pages: dict[tuple[str, int], str] = {}
        for line in index_file.with_name("pages.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                self.pages[(r["document"], r["page"])] = r["text"]
        self.by_id = {c.id: c for c in self.chunks}
        self.documents = sorted({c.document for c in self.chunks})

    def resolve_document(self, name: str) -> str | None:
        """Map whatever the model wrote ("doc 05", "05_NSE...pdf", "NSE operational modalities") to a file name."""
        if not name:
            return None
        name = name.strip()
        if name in self.meta:
            return name
        m = re.match(r"^\s*(?:doc(?:ument)?\s*)?(\d{1,2})\b", name, re.I)
        if m:
            prefix = m.group(1).zfill(2) + "_"
            for f in self.documents:
                if f.startswith(prefix):
                    return f
        low = name.lower()
        for f in self.documents:
            if low in f.lower() or f.lower().startswith(low):
                return f
        return None

    def doc_pages(self, document: str) -> list[int]:
        return sorted(p for (d, p) in self.pages if d == document)


@lru_cache(maxsize=1)
def get_corpus() -> Corpus:
    return Corpus()
