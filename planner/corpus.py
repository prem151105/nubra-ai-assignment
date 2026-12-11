"""Document ingestion: PDF/DOCX -> page-tagged chunks with document metadata.

Design choices
--------------
* The unit of citation is (document, page), so chunks never cross a page
  boundary. Long pages are split into overlapping windows.
* Word files have no fixed pages. We number them in blocks of ~3,000
  characters (roughly one printed page) and flag ``page_estimated``.
* We keep both the raw page text (for quote verification) and a normalised
  form (for search).
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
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
        )
    return out


def extract_pages(path: Path) -> list[tuple[int, str, bool]]:
    """Return [(page_number, text, page_is_estimated)]."""
    if path.suffix.lower() == ".pdf":
        import fitz  # PyMuPDF

        with fitz.open(path) as doc:
            return [(i + 1, clean_text(p.get_text()), False) for i, p in enumerate(doc)]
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
    n_chunks = n_pages = 0
    with out.open("w", encoding="utf-8") as fc, pages_out.open("w", encoding="utf-8") as fp:
        for path in files:
            for page, text, est in extract_pages(path):
                n_pages += 1
                fp.write(json.dumps({"document": path.name, "page": page, "text": text}, ensure_ascii=False) + "\n")
                for i, piece in enumerate(split_page(text)):
                    c = Chunk(f"{meta[path.name].short}-p{page}-{i}", path.name, page, piece, est)
                    fc.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
                    n_chunks += 1
    return {"documents": len(files), "pages": n_pages, "chunks": n_chunks, "index": str(out)}


class Corpus:
    """In-memory view of the index: chunks, full page texts and document metadata."""

    def __init__(self, index_file: Path | None = None):
        index_file = index_file or index_path()
        self.index_file = index_file
        if not index_file.exists():
            build_index(out=index_file)
        self.meta = load_doc_meta()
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
