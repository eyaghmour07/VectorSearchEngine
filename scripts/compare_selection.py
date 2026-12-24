"""Measure the neighbor selection rule on its own.

Both indexes use the C++ core with the same M, efConstruction and node levels.
Only the selection rule differs. The labeled query set is small (58), so 1,000
corpus vectors are also held out of the index and used as queries.

    python scripts/compare_selection.py --store-dir .codesearch-scale \
        --ground-truth data/ground_truth_scale.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from corpus import load_corpus

from codesearch.benchmark import EF_SWEEP
from codesearch.cpp_hnsw import CppHNSWIndex
from codesearch.index import FaissFlatIndex

K = 10
ROUNDS = 5


def recall(index, truth: list[set[int]], queries, ef: int) -> float:
    hits = [
        len(want & {i for i, _ in index.search(q, K, ef_search=ef)})
        for want, q in zip(truth, queries)
    ]
    return sum(hits) / (K * len(queries))


def p50_ms(index, queries, ef: int) -> float:
    samples = []
    for _ in range(ROUNDS):
        for q in queries:
            start = time.perf_counter()
            index.search(q, K, ef_search=ef)
            samples.append(time.perf_counter() - start)
    return float(np.median(samples)) * 1000


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store-dir", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    parser.add_argument("--holdout", type=int, default=1000)
    args = parser.parse_args()

    vectors, labeled = load_corpus(args.store_dir, args.ground_truth)
    order = np.random.default_rng(0).permutation(len(vectors))
    held_out = vectors[order[: args.holdout]]
    base = vectors[np.sort(order[args.holdout :])]

    flat = FaissFlatIndex(vectors.shape[1])
    flat.build(base)
    truth_held = [{i for i, _ in flat.search(q, K)} for q in held_out]
    truth_labeled = [{i for i, _ in flat.search(q, K)} for q in labeled]

    for name, diverse in (("closest", False), ("diverse", True)):
        index = CppHNSWIndex(vectors.shape[1], diverse=diverse)
        start = time.perf_counter()
        index.build(base)
        seconds = time.perf_counter() - start
        degree = (index._graph.links0 >= 0).sum(axis=1).mean()
        print(f"\n{name}: build {seconds:.1f} s, {degree:.1f} links per node on layer 0")
        print("  efSearch  recall@10 held out  recall@10 labeled  p50 ms held out")
        for ef in EF_SWEEP:
            print(
                f"  {ef:8d}  {recall(index, truth_held, held_out, ef):18.4f}"
                f"  {recall(index, truth_labeled, labeled, ef):17.4f}"
                f"  {p50_ms(index, held_out, ef):15.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
