# codesearch

[![build-and-test](https://github.com/eyaghmour07/VectorSearchEngine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eyaghmour07/VectorSearchEngine/actions/workflows/ci.yml)

Grep matches names. This CLI matches behavior: it indexes Python functions as vectors and ranks them by a natural-language description of what they do.

The point of the project is not “search that looks plausible.” It is a measured accuracy/latency tradeoff between exact (flat) search and HNSW, including an HNSW written from scratch in Python and then ported to C++.

On 52,800 functions, the C++ port is 15× faster than the Python version at the same recall, and within 10% of FAISS on p50 latency:

| index (`efSearch=16`) | recall@10 | p50 | build |
| --- | --- | --- | --- |
| exact scan | 1.000 | 1.219 ms | none |
| HNSW, Python | 0.974 | 0.331 ms | 190 s |
| HNSW, C++ | 0.974 | 0.022 ms | 12.7 s |
| HNSW, FAISS | 0.955 | 0.020 ms | 18.5 s |

Method, full curves and caveats are [below](#the-finding-the-tradeoff-appears-at-50k-not-at-6k).

## Install

Python 3.11+ and a C++17 compiler (the install step builds a small pybind11 extension). No API keys. The embedding model downloads once, then everything is local.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

The CLI exits if it is launched with an older interpreter. Python 3.9 skipped four Django production files and produced a different corpus.

```bash
pytest
```

55 tests (54 pass on 3.12; one skip is the Python 3.11+ CLI guard). GitHub Actions builds the extension and runs them on Linux and macOS.

After editing anything in `src/cpp`, run `pip install -e .` again to rebuild.

## Quickstart

```bash
git clone --depth 1 https://github.com/psf/requests.git /tmp/requests-corpus
codesearch index /tmp/requests-corpus/src --store-dir .codesearch-requests
codesearch search "retry a request after a connection failure" --store-dir .codesearch-requests
codesearch benchmark --store-dir .codesearch-requests --ground-truth data/ground_truth.json --output benchmark_results_requests.json
```

Add `--index-type cpp` to the `index` command to search with the C++ HNSW instead of the default exact scan.

Django and the 52k mixed corpus use their own stores, labels, and result files. Do not point a Django index at `data/ground_truth.json`.

![codesearch search on the Requests index](docs/cli-search.svg)

Label provenance is in `data/GROUND_TRUTH.md`.

## What was indexed

Measured 2026-12-24 on an Apple M3 (macOS arm64, 8 cores, FAISS pinned to 1 thread). Model `all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Python 3.12.16, faiss-cpu 1.15.0, sentence-transformers 6.0.1, torch 2.14.0. The corpora were indexed on 2026-09-05 and this run reused those cached embeddings, so the result files do not repeat the model revision or corpus SHAs.

| corpus | functions | labels | result file |
| --- | --- | --- | --- |
| `psf/requests` `src/` (`dae7ef63`) | 151 | `data/ground_truth.json` (30) | `benchmark_results_requests.json` |
| `django/django` `django/` (`b3f4d83a`) | 6187 | `data/ground_truth_django.json` (28) | `benchmark_results_django.json` |
| mixed 11-repo tree (below) | 52800 | remapped Requests+Django (58) | `benchmark_results_scale.json` |

The mixed tree is one `codesearch index` root at `/tmp/scale-src`:

| tree | git | functions |
| --- | --- | --- |
| CPython | `7a918411a300` | 15328 |
| SQLAlchemy | `de83fa72d787` | 6300 |
| Django | `b3f4d83aad7f` | 6187 |
| pandas | `70e6c48ff317` | 5892 |
| Ansible | `3827d66bfbdc` | 5043 |
| matplotlib | `f3877c54e25b` | 4633 |
| scikit-learn | `9bafc1c9cab9` | 3890 |
| Sphinx | `e44a40eb2f81` | 2896 |
| NumPy | `22c80bc405bc` | 2214 |
| Flask | `d318b6834711` | 266 |
| Requests | `dae7ef63b4df` | 151 |

CPython main uses syntax newer than 3.12; those files warned and were skipped. That shrinks the stdlib slice but does not invent vectors.

## The finding: the tradeoff appears at 50k, not at 6k

Recall@k is ANN vs the flat index (flat is the referee). Each query ran 5 warmup + 20 timed iterations. p50 and p95 are over all timed samples. `hnsw` is FAISS. `native` is this repo’s HNSW in Python and `cpp` is the same algorithm in C++. All use M=32 and efConstruction=200. Recall@10 is in parentheses, at `efSearch=16`.

| corpus | n | flat p50 | FAISS | native (Python) | cpp | cpp vs native |
| --- | --- | --- | --- | --- | --- | --- |
| Requests | 151 | 0.008 ms | 0.008 ms (0.983) | 0.239 ms (1.000) | 0.007 ms (1.000) | 36× |
| Django | 6187 | 0.139 ms | 0.015 ms (0.982) | 0.307 ms (0.996) | 0.017 ms (0.996) | 18× |
| mixed | 52800 | 1.219 ms | 0.020 ms (0.955) | 0.331 ms (0.974) | 0.022 ms (0.974) | 15× |

At 151 vectors FAISS is not faster than a scan. At 6,187 it saves about 0.12 ms, which is a demo, not a decision. At 52,800 it is 62× faster and saves 1.2 ms. That is the scale where approximate search is a choice.

On the mixed corpus the C++ port cut p50 from 0.331 ms to 0.022 ms (15×) at the same recall, and build time from 190 s to 12.7 s. That puts it 9% behind FAISS on p50 at `efSearch=16`, where the Python version was 17× behind.

The numbers include each index’s Python wrapper. On the two small corpora that overhead is a large share of a query, so do not read `cpp` beating FAISS at 151 vectors as a faster graph.

HNSW’s tail is worse than flat’s. On the mixed corpus at `efSearch=16`, p95/p50 is 1.0× for flat, 1.4× for FAISS and 1.6× for `cpp`.

### Repeating a query hides cache misses

p50 and p95 above time the same query back to back, so the vectors it touches are already in CPU cache. The “rotating p50” column runs every other query in between. Flat barely changes because it reads everything anyway. At `efSearch=64` on the mixed corpus, FAISS goes from 0.047 to 0.090 ms and `cpp` from 0.053 to 0.093 ms. Even that is optimistic, since 58 queries still share some cache: over 1,000 different queries (see [Neighbor selection](#neighbor-selection)) `cpp` takes 0.062 ms at `efSearch=16`, not 0.027 ms. Real traffic would look more like the larger number.

### Mixed corpus (52800 vectors)

From `benchmark_results_scale.json` `results`. On-disk: flat 77.3 MB, FAISS 91.1 MB, native 85.7 MB, cpp 90.6 MB. Build: FAISS 18.5 s, native 190 s, cpp 12.7 s, cpp-diverse 12.4 s.

| index | efSearch | recall@10 | p50 (ms) | p95 (ms) | rotating p50 (ms) | vs flat |
| --- | --- | --- | --- | --- | --- | --- |
| flat | — | 1.000 | 1.219 | 1.243 | 1.223 | 1.0× |
| hnsw (FAISS) | 16 | 0.955 | 0.020 | 0.028 | 0.025 | 62× |
| hnsw (FAISS) | 32 | 0.991 | 0.029 | 0.042 | 0.048 | 42× |
| hnsw (FAISS) | 64 | 1.000 | 0.047 | 0.084 | 0.090 | 26× |
| hnsw (FAISS) | 128 | 1.000 | 0.086 | 0.172 | 0.184 | 14× |
| hnsw (FAISS) | 256 | 1.000 | 0.170 | 0.329 | 0.379 | 7.2× |
| native (Python) | 16 | 0.974 | 0.331 | 0.423 | 0.354 | 3.7× |
| native (Python) | 32 | 0.986 | 0.565 | 0.653 | 0.639 | 2.2× |
| native (Python) | 64 | 0.998 | 1.087 | 1.257 | 1.203 | 1.1× |
| native (Python) | 128 | 0.998 | 2.100 | 2.367 | 2.367 | 0.6× |
| native (Python) | 256 | 1.000 | 4.134 | 4.650 | 4.702 | 0.3× |
| cpp | 16 | 0.974 | 0.022 | 0.035 | 0.027 | 57× |
| cpp | 32 | 0.986 | 0.032 | 0.050 | 0.051 | 38× |
| cpp | 64 | 0.998 | 0.053 | 0.090 | 0.093 | 23× |
| cpp | 128 | 0.998 | 0.096 | 0.186 | 0.184 | 13× |
| cpp | 256 | 1.000 | 0.182 | 0.370 | 0.356 | 6.7× |
| cpp-diverse | 16 | 0.959 | 0.018 | 0.026 | 0.024 | 69× |
| cpp-diverse | 32 | 0.991 | 0.028 | 0.044 | 0.049 | 43× |
| cpp-diverse | 64 | 0.998 | 0.051 | 0.086 | 0.098 | 24× |
| cpp-diverse | 128 | 1.000 | 0.091 | 0.182 | 0.198 | 13× |
| cpp-diverse | 256 | 1.000 | 0.178 | 0.364 | 0.391 | 6.9× |

Headline: **the C++ HNSW at `efSearch=16` was 57× faster than exact search at 97.4% recall@10.** FAISS at the same setting was 62× faster at 95.5%.

`efSearch` 64+ on FAISS reported recall@10 = 1.0 while staying far faster than flat, so that is not a silent exact scan. The misses live at 16 and 32.

### Django (6187 vectors)

![codesearch benchmark on the Django index](docs/cli-benchmark.svg)

From `benchmark_results_django.json` `results`. Build: FAISS 0.66 s, native 19.4 s, cpp 0.75 s. The image is rendered from that file by `docs/render_screens.py`.

| index | efSearch | recall@10 | p50 (ms) | p95 (ms) | rotating p50 (ms) | vs flat |
| --- | --- | --- | --- | --- | --- | --- |
| flat | — | 1.000 | 0.139 | 0.140 | 0.139 | 1.0× |
| hnsw (FAISS) | 16 | 0.982 | 0.015 | 0.020 | 0.015 | 9.5× |
| hnsw (FAISS) | 32 | 0.996 | 0.021 | 0.027 | 0.022 | 6.7× |
| hnsw (FAISS) | 64 | 1.000 | 0.033 | 0.041 | 0.039 | 4.1× |
| hnsw (FAISS) | 128 | 1.000 | 0.058 | 0.074 | 0.077 | 2.4× |
| hnsw (FAISS) | 256 | 1.000 | 0.117 | 0.151 | 0.157 | 1.2× |
| native (Python) | 16 | 0.996 | 0.307 | 0.363 | 0.311 | 0.5× |
| native (Python) | 32 | 1.000 | 0.542 | 0.572 | 0.549 | 0.3× |
| native (Python) | 64 | 1.000 | 1.011 | 1.076 | 1.025 | 0.1× |
| native (Python) | 128 | 1.000 | 1.970 | 2.037 | 1.993 | 0.07× |
| native (Python) | 256 | 1.000 | 3.863 | 3.998 | 3.928 | 0.04× |
| cpp | 16 | 0.996 | 0.017 | 0.025 | 0.018 | 8.2× |
| cpp | 32 | 1.000 | 0.024 | 0.034 | 0.026 | 5.7× |
| cpp | 64 | 1.000 | 0.039 | 0.053 | 0.043 | 3.5× |
| cpp | 128 | 1.000 | 0.063 | 0.087 | 0.070 | 2.2× |
| cpp | 256 | 1.000 | 0.111 | 0.140 | 0.128 | 1.2× |
| cpp-diverse | 16 | 0.982 | 0.012 | 0.017 | 0.013 | 11× |
| cpp-diverse | 32 | 0.996 | 0.019 | 0.025 | 0.020 | 7.3× |
| cpp-diverse | 64 | 1.000 | 0.032 | 0.042 | 0.035 | 4.3× |
| cpp-diverse | 128 | 1.000 | 0.056 | 0.072 | 0.064 | 2.5× |
| cpp-diverse | 256 | 1.000 | 0.101 | 0.125 | 0.118 | 1.4× |

At 6k, the Python HNSW is slower than brute force. FAISS and the C++ version are not.

### Requests (151 vectors)

From `benchmark_results_requests.json` `results`. Build: FAISS 0.003 s, native 0.15 s, cpp 0.003 s.

| index | efSearch | recall@10 | p50 (ms) | p95 (ms) | rotating p50 (ms) | vs flat |
| --- | --- | --- | --- | --- | --- | --- |
| flat | — | 1.000 | 0.008 | 0.009 | 0.009 | 1.0× |
| hnsw (FAISS) | 16 | 0.983 | 0.008 | 0.009 | 0.009 | 1.0× |
| hnsw (FAISS) | 32 | 0.997 | 0.010 | 0.011 | 0.010 | 0.8× |
| hnsw (FAISS) | 64 | 1.000 | 0.013 | 0.018 | 0.016 | 0.7× |
| hnsw (FAISS) | 128 | 1.000 | 0.021 | 0.033 | 0.034 | 0.4× |
| hnsw (FAISS) | 256 | 1.000 | 0.025 | 0.039 | 0.037 | 0.3× |
| native (Python) | 16 | 1.000 | 0.239 | 0.260 | 0.239 | 0.03× |
| native (Python) | 32 | 1.000 | 0.445 | 0.477 | 0.445 | 0.02× |
| native (Python) | 64 | 1.000 | 0.870 | 0.900 | 0.872 | 0.010× |
| native (Python) | 128 | 1.000 | 1.690 | 1.715 | 1.689 | 0.005× |
| native (Python) | 256 | 1.000 | 1.962 | 1.985 | 1.962 | 0.004× |
| cpp | 16 | 1.000 | 0.007 | 0.008 | 0.007 | 1.2× |
| cpp | 32 | 1.000 | 0.008 | 0.009 | 0.009 | 1.0× |
| cpp | 64 | 1.000 | 0.011 | 0.013 | 0.012 | 0.8× |
| cpp | 128 | 1.000 | 0.015 | 0.019 | 0.017 | 0.6× |
| cpp | 256 | 1.000 | 0.016 | 0.020 | 0.019 | 0.5× |
| cpp-diverse | 16 | 0.993 | 0.004 | 0.005 | 0.005 | 2.0× |
| cpp-diverse | 32 | 0.997 | 0.006 | 0.007 | 0.006 | 1.4× |
| cpp-diverse | 64 | 1.000 | 0.008 | 0.010 | 0.009 | 1.0× |
| cpp-diverse | 128 | 1.000 | 0.011 | 0.013 | 0.012 | 0.8× |
| cpp-diverse | 256 | 1.000 | 0.011 | 0.014 | 0.013 | 0.8× |

When the corpus fits in one brute-force scan there is little to win. The Python version never beats flat here.

`benchmark_results.json` is a pointer, not a measured run.

## Porting the HNSW to C++

`scripts/profile_native.py` splits a Python query into steps. On the mixed corpus at `efSearch=16`:

| step | share of query |
| --- | --- |
| convert neighbor list to an array | 6% |
| copy neighbor rows out of the matrix | 23% |
| dot products | 16% |
| box ids and scores into tuples | 37% |
| heaps, visited set, the rest | 18% |

Only 16% was arithmetic. More than half of the layer 0 distances (958 computed, 419 unique nodes) were also for nodes already visited, because NumPy scores a whole neighbor list at once.

The C++ version in `src/cpp` keeps the algorithm and changes the layout:

- Vectors are one block, and layer 0 links are one fixed-stride block, so finding a node’s neighbors is an index calculation.
- Visited nodes are marked by writing the current search number into an array, so clearing the marks is one increment.
- Visited neighbors are skipped before the dot product.
- The dot product keeps 16 separate running sums, which lets the compiler use SIMD without `-ffast-math`.

Both versions draw node levels from the same seed. On the mixed corpus they agree on 99.997% of layer 0 links and have equal recall@10 at every `efSearch`.

## Neighbor selection

`cpp` keeps the closest M candidates. `cpp-diverse` uses the heuristic from the HNSW paper (Algorithm 4): skip a candidate if a neighbor already kept is at least as close to it as the new node is. `scripts/compare_selection.py` changes only this rule. It holds 1,000 vectors out of the mixed corpus and uses them as queries, since 58 labeled queries is a small sample.

| efSearch | closest recall@10 | diverse recall@10 | closest p50 (ms) | diverse p50 (ms) |
| --- | --- | --- | --- | --- |
| 16 | 0.9661 | 0.9625 | 0.062 | 0.065 |
| 32 | 0.9867 | 0.9875 | 0.100 | 0.109 |
| 64 | 0.9958 | 0.9962 | 0.167 | 0.189 |
| 128 | 0.9985 | 0.9992 | 0.291 | 0.336 |
| 256 | 0.9991 | 0.9997 | 0.529 | 0.604 |

The diverse graph has 27.4 links per node on layer 0 instead of 52.0, for about the same recall. It is slightly worse at `efSearch=16` and slightly better from 32 up. It is not faster here: at `efSearch=64` it computes about as many distances (1,301 vs 1,232 per query), because fewer of its links lead to nodes already seen. So on this corpus it is not a clear win. It matters more for tightly clustered data, where keeping only the closest neighbors can cut a cluster off from the rest of the graph; there is a test for that case.

## Labeled search quality

Flat hit@10 against the hand-written labels:

| corpus | hit@10 |
| --- | --- |
| Requests | 29/30 |
| Django | 20/28 |
| mixed (same 58 labels, more distractors) | 40/58 |

The isolated sets score 49/58 together. Nine of those hits disappear in the mixed tree. Eight are Requests queries that now lose to the same idea in urllib, Ansible, Sphinx, or matplotlib (`HTTPAdapter.send` → `UnixHTTPConnection.connect`, `_basic_auth_str` → `basic_auth_header`, `prepare_url` → `urlencode`). One is Django `QuerySet.update_or_create`, which SQLAlchemy’s `_emit_update_statements` outranks. The original eight Django misses stay misses. Distractors are other libraries’ copies of the same verb, not random neighbors.

### Why Django is 71% and Requests is 97%

The eight Django misses were inspected against the top-10 (and top-50) of the flat index. They are not random rank noise. They fall into two classes.

**Overloaded framework vocabulary.** The paraphrase uses a word Django also uses for a different mechanism. “return an existing row or create it if the lookup misses” never retrieved `QuerySet.get_or_create`; it retrieved `Lookup`, `Query.build_lookup`, and `get_lookup` because “lookup” in Django means a field comparison, not a get-or-insert. “set a cookie” ranked `CookieStorage._update_cookie` and `set_signed_cookie` above `HttpResponseBase.set_cookie`. “send an email” ranked `AdminEmailHandler.send_mail` and `EmailBackend._send` above `send_mail`. “join related objects… N+1” ranked `prefetch_related` and SQL `join` helpers above `select_related`.

**Private hooks instead of the public name.** “run a block of ORM writes as one database transaction” is `transaction.atomic`, but the labeled chunk is `Atomic.__enter__` (rank 32). “temporarily change Django settings inside a test” ranked `override_settings.decorate_class` and `modify_settings`; `override_settings.enable` is not in the top 50. The query describes the feature; the label is the implementation entry the parser extracted.

Requests fails less because an HTTP client’s public verbs — retry, redirect, cookie jar, JSON body — line up with both the docstrings and the identifiers. MiniLM is matching shared words, not proving it understands ORM transactions.

Chunking strategy, labeled hit@10 on the per-repo sets (flat):

| strategy | requests (30) | django (28) |
| --- | --- | --- |
| `full` | 29/30 | 20/28 |
| `sig` | 28/30 | 12/28 |
| `sig-doc` | 27/30 | 19/28 |

`full` was best on both. The body slice helps more than the docstring alone.

## Tradeoffs

HNSW trades exactness for speed by walking a sparse neighbor graph. `efSearch` is how hard to look. Lower is faster and missier; higher converges to the flat ranking and gives the speedup back. Publish the whole curve, including the 100% rows — they show that convergence, and the leftover latency vs flat shows the walk is still approximate.

Vectors are L2-normalized and every index uses inner product. A `SyntaxError` in one source file logs a warning and indexing continues. That is the only exception the parser swallows.

FAISS and PyTorch each ship an OpenMP runtime. Embedding runs in a worker process so those libraries never initialize two copies in the same address space. The process does not set `KMP_DUPLICATE_LIB_OK`.

`--index-type` takes `flat`, `hnsw`, `native`, `cpp` or `cpp-diverse`. The Python version stays in the repo as the readable reference that the C++ one is tested against.

## License

MIT, see [LICENSE](LICENSE).
