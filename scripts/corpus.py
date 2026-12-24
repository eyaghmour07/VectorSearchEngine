"""Load the vectors and query embeddings that `codesearch index` left on disk."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from codesearch.embedder import Embedder
from codesearch.index import FaissFlatIndex


def load_corpus(store: Path, ground_truth: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    flat = FaissFlatIndex(384)
    flat.load(store / "index.faiss")
    vectors = flat._index.reconstruct_n(0, flat.ntotal)
    embedder = Embedder(cache_dir=store / "embed_cache")
    entries = json.loads(ground_truth.read_text(encoding="utf-8"))
    queries = embedder.encode([entry["query"] for entry in entries], show_progress=False)
    return vectors, list(queries)
