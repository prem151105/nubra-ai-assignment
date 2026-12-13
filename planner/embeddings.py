"""Dense (embedding) index used alongside BM25.

Why: BM25 alone put only ~59% of the eval key points' source pages in front of
the drafter (14 chunks). The misses were vocabulary gaps - a scenario says
"one key shared by all users", the rule says "unique vendor client specific API
key". A small local embedding model closes much of that gap (hybrid: 72% at the
same 14 chunks, 81% at 24) without any API, key or network call at query time.

The model (BAAI/bge-small-en-v1.5, 33M params, ONNX via fastembed) runs on CPU.
Chunk vectors are computed once by ``python -m planner ingest`` and stored next
to the chunk index; a query takes a few milliseconds. If fastembed or the
vector file is missing, retrieval falls back to BM25 only (logged once).
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from pathlib import Path

import numpy as np

from .config import ROOT

log = logging.getLogger("planner.embeddings")

MODEL_NAME = os.environ.get("PLANNER_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CACHE_DIR = Path(os.environ.get("PLANNER_EMBED_CACHE", ROOT / ".cache" / "fastembed"))


def chunk_text(chunk) -> str:
    # Document name (without the numeric prefix) gives the vector some context about the source.
    return f"{chunk.document[3:].rsplit('.', 1)[0]}: {chunk.text}"


def _model():
    from fastembed import TextEmbedding

    return TextEmbedding(MODEL_NAME, cache_dir=str(CACHE_DIR))


def _fingerprint(chunks) -> str:
    return hashlib.sha256("\x00".join(c.id + "\x01" + c.text for c in chunks).encode("utf-8")).hexdigest()


def vectors_path(index_file: Path) -> Path:
    return index_file.with_name("embeddings.npy")


def build_vectors(chunks, index_file: Path) -> Path:
    """Embed every chunk and save (vectors, chunk ids, model name)."""
    out = vectors_path(index_file)
    ids_file = out.with_suffix(".json")
    ids = [c.id for c in chunks]
    if out.exists() and ids_file.exists():
        meta = json.loads(ids_file.read_text(encoding="utf-8"))
        if meta.get("sha256") == _fingerprint(chunks) and meta.get("model") == MODEL_NAME:
            log.info("embeddings up to date (%d chunks)", len(ids))
            return out
    log.info("embedding %d chunks with %s (one-off, a few minutes on CPU)", len(ids), MODEL_NAME)
    E = np.array(list(_model().embed([chunk_text(c) for c in chunks], batch_size=32)), dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    np.save(out, E)
    ids_file.write_text(json.dumps({"model": MODEL_NAME, "sha256": _fingerprint(chunks), "ids": ids}), encoding="utf-8")
    return out


class DenseIndex:
    def __init__(self, vectors: np.ndarray, ids: list[str]):
        self.E = vectors
        self.ids = ids
        self._model = None
        self._lock = threading.Lock()

    @classmethod
    def load(cls, chunks, index_file: Path) -> "DenseIndex | None":
        if os.environ.get("PLANNER_DENSE", "1") == "0":
            return None
        path = vectors_path(index_file)
        ids_file = path.with_suffix(".json")
        if not (path.exists() and ids_file.exists()):
            log.warning("no embeddings at %s; retrieval uses BM25 only (run `python -m planner ingest`)", path)
            return None
        meta = json.loads(ids_file.read_text(encoding="utf-8"))
        if meta.get("sha256") != _fingerprint(chunks):
            log.warning("embeddings are stale (chunks changed); retrieval uses BM25 only until re-ingest")
            return None
        try:
            import fastembed  # noqa: F401
        except ImportError:
            log.warning("fastembed not installed; retrieval uses BM25 only")
            return None
        return cls(np.load(path), meta["ids"])

    def _embed_query(self, q: str) -> np.ndarray:
        with self._lock:  # lazy, thread-safe model load
            if self._model is None:
                self._model = _model()
        v = np.asarray(next(iter(self._model.query_embed([q]))), dtype=np.float32)
        return v / np.linalg.norm(v)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """(chunk position, cosine) for the k nearest chunks."""
        s = self.E @ self._embed_query(query)
        top = np.argpartition(-s, min(k, len(s) - 1))[:k]
        return sorted(((int(i), float(s[i])) for i in top), key=lambda t: -t[1])
