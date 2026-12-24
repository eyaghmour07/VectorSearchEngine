from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from codesearch.cpp_hnsw import CppHNSWIndex
from codesearch.embedder import l2_normalize
from codesearch.index import FaissFlatIndex, create_index
from codesearch.native_hnsw import NativeHNSWIndex


def _random_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.normal(size=(n, dim)).astype(np.float32))


def _recall(index, exact, queries, k: int = 10) -> float:
    found = 0
    for q in queries:
        truth = {i for i, _ in exact.search(q, k)}
        found += len(truth & {i for i, _ in index.search(q, k)})
    return found / (k * len(queries))


@pytest.mark.parametrize("diverse", [False, True])
def test_builds_the_same_graph_as_python(diverse: bool) -> None:
    vectors = _random_vectors(400, 24)
    py = NativeHNSWIndex(24, m=8, ef_construction=40, diverse=diverse)
    cpp = CppHNSWIndex(24, m=8, ef_construction=40, diverse=diverse)
    py.build(vectors)
    cpp.build(vectors)
    shared = total = 0
    for ours, theirs in zip(cpp._graph.links0, py._graph):
        shared += len(set(ours.tolist()) & set(theirs[0]))
        total += len(theirs[0])
    # Rounding can flip a near tie on another CPU, so allow a little drift.
    assert shared / total > 0.99
    assert (cpp._graph.links0 >= 0).sum() == pytest.approx(total, rel=0.01)


def test_recall_matches_python() -> None:
    vectors = _random_vectors(600, 24)
    queries = _random_vectors(50, 24, seed=1)
    exact = FaissFlatIndex(24)
    exact.build(vectors)
    recalls = []
    for cls in (NativeHNSWIndex, CppHNSWIndex):
        index = cls(24, m=8, ef_construction=40, ef_search=20)
        index.build(vectors)
        recalls.append(_recall(index, exact, queries))
    assert recalls[1] == pytest.approx(recalls[0], abs=0.01)
    assert recalls[1] > 0.8


def test_high_ef_search_equals_exact_search() -> None:
    # 19 is not a multiple of 16, so this also covers the dot product tail.
    vectors = _random_vectors(200, 19)
    index = CppHNSWIndex(19, m=8, ef_construction=64)
    index.build(vectors)
    for q in _random_vectors(10, 19, seed=2):
        hits = index.search(q, 5, ef_search=200)
        sims = vectors @ q
        assert [i for i, _ in hits] == np.argsort(-sims)[:5].tolist()
        assert [s for _, s in hits] == pytest.approx(np.sort(sims)[::-1][:5].tolist(), abs=1e-5)


def test_save_load_round_trip(tmp_path: Path) -> None:
    vectors = _random_vectors(300, 16)
    index = CppHNSWIndex(16, m=6)
    index.build(vectors)
    index.save(tmp_path / "graph.npz")

    restored = CppHNSWIndex(16)
    restored.load(tmp_path / "graph.npz")
    assert restored.ntotal == 300
    assert restored.m == 6
    for q in _random_vectors(5, 16, seed=3):
        assert restored.search(q, 10) == index.search(q, 10)


def test_load_rejects_out_of_range_links(tmp_path: Path) -> None:
    index = CppHNSWIndex(8, m=4)
    index.build(_random_vectors(20, 8))
    index.save(tmp_path / "graph.npz")
    data = dict(np.load(tmp_path / "graph.npz"))
    data["links0"][3, 0] = 999
    np.savez(tmp_path / "bad.npz", **data)
    with pytest.raises(ValueError, match="bad link"):
        CppHNSWIndex(8).load(tmp_path / "bad.npz")


def test_empty_and_tiny_indexes() -> None:
    index = CppHNSWIndex(4)
    assert index.search(np.ones(4), 3) == []
    index.build(np.zeros((0, 4), dtype=np.float32))
    assert index.search(np.ones(4), 3) == []
    index.build(_random_vectors(2, 4))
    assert len(index.search(np.ones(4), 10)) == 2


def test_rejects_bad_input() -> None:
    index = CppHNSWIndex(4)
    with pytest.raises(ValueError, match="Expected dim"):
        index.build(np.zeros((3, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="NaN"):
        index.build(np.full((3, 4), np.nan, dtype=np.float32))
    index.build(_random_vectors(3, 4))
    with pytest.raises(ValueError, match="k must be"):
        index.search(np.ones(4), 0)
    with pytest.raises(ValueError, match="ef_search"):
        index.search(np.ones(4), 1, ef_search=0)
    with pytest.raises(ValueError, match="Query dim"):
        index.search(np.ones(5), 1)


def test_create_index_returns_the_cpp_index() -> None:
    assert create_index("cpp", 8).diverse is False
    assert create_index("cpp-diverse", 8).diverse is True


def _reachable(index: CppHNSWIndex) -> int:
    links = index._graph.links0
    seen = {index._graph.enter}
    stack = list(seen)
    while stack:
        for nxt in links[stack.pop()].tolist():
            if nxt >= 0 and nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return len(seen)


def test_diverse_selection_keeps_clusters_connected() -> None:
    # Tight clusters bigger than the link limit. Keeping only the closest
    # neighbors spends every link inside a cluster and cuts it off.
    centers = _random_vectors(10, 16)
    noise = np.random.default_rng(1).normal(scale=0.001, size=(400, 16))
    vectors = l2_normalize((np.repeat(centers, 40, axis=0) + noise).astype(np.float32))
    closest = CppHNSWIndex(16, m=4)
    diverse = CppHNSWIndex(16, m=4, diverse=True)
    closest.build(vectors)
    diverse.build(vectors)
    assert _reachable(closest) < 400
    assert _reachable(diverse) == 400
