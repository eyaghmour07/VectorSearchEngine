"""Python wrapper around the C++ HNSW core in src/cpp.

Same algorithm and defaults as native_hnsw.py, and the node levels come from
the same seeded generator, so both versions build close to the same graph.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from codesearch._hnsw import HnswGraph
from codesearch.index import DEFAULT_EF_CONSTRUCTION, DEFAULT_EF_SEARCH, DEFAULT_HNSW_M, VectorIndex


class CppHNSWIndex(VectorIndex):
    def __init__(
        self,
        dim: int,
        m: int = DEFAULT_HNSW_M,
        ef_construction: int = DEFAULT_EF_CONSTRUCTION,
        ef_search: int = DEFAULT_EF_SEARCH,
        diverse: bool = False,
    ) -> None:
        if ef_search < 1:
            raise ValueError("ef_search must be >= 1")
        self.dim = dim
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.diverse = diverse
        self._graph = self._new_graph()

    def _new_graph(self) -> HnswGraph:
        return HnswGraph(self.dim, self.m, self.ef_construction, self.diverse)

    def build(self, vectors: np.ndarray) -> None:
        if vectors.ndim != 2:
            raise ValueError(f"Expected 2D vectors, got shape {vectors.shape}")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"Expected dim {self.dim}, got {vectors.shape[1]}")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contain NaN or infinity")
        rng = np.random.default_rng(0)
        levels = rng.exponential(1.0 / np.log(self.m), size=len(vectors)).astype(np.int32)
        graph = self._new_graph()
        graph.build(vectors, levels)
        self._graph = graph

    def search(
        self,
        query_vector: np.ndarray,
        k: int,
        *,
        ef_search: int | None = None,
    ) -> list[tuple[int, float]]:
        if k < 1:
            raise ValueError("k must be >= 1")
        resolved = self.ef_search if ef_search is None else int(ef_search)
        if resolved < 1:
            raise ValueError("ef_search must be >= 1")
        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim == 2 and query.shape[0] == 1:
            query = query[0]
        if query.ndim != 1:
            raise ValueError(f"Expected a single query vector, got shape {query.shape}")
        if query.shape[0] != self.dim:
            raise ValueError(f"Query dim {query.shape[0]} does not match index dim {self.dim}")
        return self._graph.search(query, k, resolved)

    def save(self, path: str | Path) -> None:
        graph = self._graph
        with Path(path).open("wb") as handle:
            np.savez(
                handle,
                vectors=graph.vectors,
                levels=graph.levels,
                links0=graph.links0,
                upper=graph.upper,
                enter=np.int32(graph.enter),
                m=np.int32(self.m),
            )

    def load(self, path: str | Path) -> None:
        with np.load(path) as data:
            vectors = data["vectors"]
            if vectors.ndim != 2 or vectors.shape[1] != self.dim:
                raise ValueError(f"C++ HNSW at {path} has shape {vectors.shape}")
            m = int(data["m"])
            graph = HnswGraph(self.dim, m, self.ef_construction, self.diverse)
            graph.restore(
                vectors, data["levels"], data["links0"], data["upper"], int(data["enter"])
            )
        self.m = m
        self._graph = graph

    @property
    def ntotal(self) -> int:
        return int(self._graph.size)
