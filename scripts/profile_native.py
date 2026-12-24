"""Break down where a query goes in the pure Python HNSW.

Records which neighbor lists a query reads, then replays them while adding one
step of `_neighbor_scores` at a time. Avoids cProfile, which inflates the cost
of small calls.

    python scripts/profile_native.py --store-dir .codesearch-scale \
        --ground-truth data/ground_truth_scale.json
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from corpus import load_corpus

from codesearch.native_hnsw import NativeHNSWIndex

REPEATS = 20


class Recorder(NativeHNSWIndex):
    def _neighbor_scores(self, node, level, query):
        ids = self._neighbors(node, level)
        if ids:
            self.log.append((level, ids))
        return super()._neighbor_scores(node, level, query)


def median_ms(fn, count: int) -> float:
    runs = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        fn()
        runs.append((time.perf_counter() - start) / count * 1000)
    return float(np.median(runs))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store-dir", type=Path, required=True)
    parser.add_argument("--ground-truth", type=Path, required=True)
    args = parser.parse_args()
    vectors, queries = load_corpus(args.store_dir, args.ground_truth)

    index = Recorder(vectors.shape[1])
    index.log = []
    start = time.perf_counter()
    index.build(vectors)
    print(f"build {time.perf_counter() - start:.1f} s for {len(vectors)} vectors")

    def to_array(ids, q):
        return np.asarray(ids, dtype=np.int64)

    def gather(ids, q):
        return vectors[to_array(ids, q)]

    def dot(ids, q):
        return gather(ids, q) @ q

    def to_tuples(ids, q):
        arr = to_array(ids, q)
        return [(int(i), float(s)) for i, s in zip(arr, vectors[arr] @ q)]

    steps = [
        ("list to array", to_array),
        ("copy neighbor rows", gather),
        ("dot product", dot),
        ("box into tuples", to_tuples),
    ]
    for ef in (16, 64):
        logs = []
        for q in queries:
            index.log = []
            index.search(q, 10, ef_search=ef)
            logs.append(index.log)
        base = [[ids for level, ids in log if level == 0] for log in logs]
        scored = np.mean([sum(map(len, lists)) for lists in base])
        unique = np.mean([len(set().union(*lists)) for lists in base])

        plain = NativeHNSWIndex(vectors.shape[1])
        plain.__dict__.update(index.__dict__)
        total = median_ms(
            lambda: [plain.search(q, 10, ef_search=ef) for q in queries], len(queries)
        )
        print(f"\nefSearch={ef}: {total:.3f} ms per query")
        print(f"  layer 0 distances {scored:.0f}, unique nodes {unique:.0f}")
        previous = 0.0
        for name, step in steps:
            cost = median_ms(
                lambda: [step(ids, q) for q, log in zip(queries, logs) for _, ids in log],
                len(queries),
            )
            print(f"  {name:20s} {cost - previous:.3f} ms  {(cost - previous) / total:4.0%}")
            previous = cost
        print(f"  {'heaps, visited, rest':20s} {total - previous:.3f} ms  {1 - previous / total:4.0%}")


if __name__ == "__main__":
    main()
