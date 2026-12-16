# Similarity Search Engine: Member 2 (Similarity Search & Benchmarking)

This module is a CPU similarity search engine. It returns the 10 nearest questions among up to
**500,000 vectors**, using **NumPy** and **FAISS-CPU** only; it has no PyTorch dependency.
It reads Member 1's exported embeddings from `artifacts/`; the file contract is described in
`docs/PROJECT_REPORT.md` §2.

> This README was the repository's top-level README on the `member2/similarity-search`
> branch. It was displaced by the Member 1 specification during the merge and is restored here,
> updated for the post-review fixes ([changes](#changes-after-the-code-review)).

---

## Layout

```text
search/
├── base.py          # SearchIndex protocol, input validation, tie-break & cache helpers
├── loader.py        # Artifact & mock loader: split selection, subset manifests, metadata checks
├── metrics.py       # L2 normalization, zero-vector policy, exact NumPy reference scoring
├── flat.py          # Exact search: FAISS IndexFlatIP / IndexFlatL2 + IndexIDMap2 + exact-result cache
├── lsh.py           # Random-hyperplane LSH written from scratch in NumPy (exact re-ranking)
├── ivf.py           # FAISS IndexIVFFlat (k-means coarse quantizer + nprobe)
├── hnsw.py          # FAISS IndexHNSWFlat + IndexIDMap2
├── factory.py       # YAML config (with `inherit:`), dotted overrides, split/variant helpers, index factory
├── evaluation.py    # ANN Recall@10, subset-aware Semantic Recall@10, 3-seed mean ± std (ddof=1)
├── benchmark.py     # Single-query latency (pinned FAISS threads), build time, peak RSS, CSV
├── experiments.py   # E2, E5, E6, E7 runners + plots, live-swap demo
├── generate_mock.py # Seeded synthetic corpus/queries (random & clustered)
└── tests/           # test_metrics, test_indexes, test_evaluation, test_contract, test_fixes
```

## Setup

From the project root, with the project venv (`requirements.txt`):

```powershell
python -m pytest -q search/tests
```

## Configuration

Any config file works with every command:
- `configs/default.yaml` (standalone);
- the shared `configs/base.yaml`;
- a Member 1 variant such as `configs/gru.yaml` or `configs/lstm_last.yaml`. Variant files declare `inherit: base.yaml`, and their parent is resolved automatically.

Override any key with `--override key.path=value`.

| Key | Meaning |
|---|---|
| `encoder.type` + `encoder.pooling` | Which export to load. Mean pooling uses `artifacts/embeddings/<type>/`; other pooling uses `<type>_<pooling>/` (e.g. `lstm_last`). |
| `seed` | Embedding seed (`seed_<seed>/`). LSH hyperplanes and IVF k-means also use this seed unless `search.lsh.seed` / `search.ivf.seed` is set. |
| `data.corpus_size` | 10000 / 100000 / 500000. Real data is sliced with `artifacts/subsets/corpus_<N>.npy`; a missing manifest is an error. |
| `evaluation.split` / `--split` | **`test` by default.** Use `validation` (or `val`) for tuning, or `all` for both splits together (diagnostics only). |
| `evaluation.cpu_threads` (or `search_threads`) | FAISS threads used while timing queries. Default 1. Builds use all cores. |
| `search.*` | `index` (flat/lsh/ivf/hnsw), `metric` (cosine/dot/euclidean), `normalize`, plus per-index parameters |

## Mock data (development without Member 1)

```powershell
python -m search.generate_mock --mode clustered --n 10000 --d 256 --q 200 --seed 42 --out artifacts/mock/10k
python -m search.benchmark --artifacts-dir artifacts/mock/10k --override search.index=hnsw --out results/mock_10k_hnsw.csv
```

**How the mock data is built:**
- IDs are non-contiguous (`1000 + 2·i`), so an index that returns row numbers instead of IDs fails loudly.
- Norms vary in [0.5, 3], so raw dot product, raw L2 and cosine behave differently.
- Each query has one planted neighbour.
- All noise is scaled by `1/√d`. Clusters therefore have a cluster-mate cosine of about 0.74, and each query has a cosine of about 0.96 to its planted neighbour. The noise is set with `--cluster-spread` and `--query-noise` in `generate_mock_dataset`.

## Real embeddings

```powershell
# One configuration on the test queries (CSV row + console summary)
python -m search.benchmark --config configs/lstm.yaml --override search.index=hnsw --out results/lstm_hnsw.csv

# E2: cosine vs dot vs Euclidean, raw and unit-normalized (exact Flat)
python -m search.experiments e2 --config configs/lstm.yaml --seeds 42 43 44 --out-dir results/search/e2/lstm
# E5: corpus scaling 10k / 100k / 500k, Flat vs HNSW (needs 500k exports)
python -m search.experiments e5 --config configs/lstm.yaml --seeds 42 43 44 --out-dir results/search/e5
# E6: Transformer index queried with GRU vectors (on Flat and on the configured index)
python -m search.experiments e6 --config configs/base.yaml --corpus-encoder transformer --query-encoder gru --seeds 42 43 44 --out-dir results/search/e6
# E7: LSH / IVF / HNSW sweeps per encoder; --structural also sweeps IVF nlist and HNSW M
python -m search.experiments e7 --config configs/base.yaml --seeds 42 43 44 --out-dir results/search/e7 [--structural]
```

All runners take `--split` (default `test`) and `--seeds`.

**Benchmark CSV columns:**
- The original 19 columns stay first, in the same order.
- Five columns are appended after them:
  - `query_split`;
  - `evaluated_queries`, the queries with at least one relevant item in the corpus;
  - `excluded_queries`;
  - `search_threads`;
  - `lsh_avg_candidates`, the mean number of re-ranked candidates per query; LSH only.

## Live demos (oral exam)

```powershell
# Swap index / metric / parameters with no code change (precomputed test-query vectors)
python -m search.experiments live-swap --config configs/lstm.yaml --override search.index=ivf --override search.ivf.nprobe=32
python -m search.experiments live-swap --config configs/lstm.yaml --override search.index=lsh --override search.metric=euclidean

# Type a new question: Member 1 encoder + this index, timed end to end (encode + search)
python -m src.cli query --config configs/lstm.yaml --seed 42 --text "How do I learn Python?"
python -m src.cli query --config configs/lstm.yaml --seed 42 --corpus-size 500000 --benchmark 1000

# Side by side: one question, top 5 from two encoders (exact search; --qid marks labelled duplicates with *)
python -m src.cli compare --configs configs/lstm.yaml configs/bow.yaml --qid 758
```

The `query` command refuses to run when the exported corpus vectors come from a different checkpoint
than the encoder, which is exactly the silent failure that E6 demonstrates.

## Changes after the code review

| Issue found in the review | Fix |
|---|---|
| Validation and test queries were always evaluated together | `--split` / `evaluation.split`, **test by default**. Each row records `query_split`. |
| The clustered mock geometry was degenerate: unscaled noise of norm about 16 swamped the unit directions | Noise is scaled by `1/√d` and its spread is configurable. Tests now check that the geometry is meaningful. |
| Queries without relevant items were dropped silently | Their number is reported (`evaluated_queries`, `excluded_queries`). |
| `peak_rss_bytes` was the larger of three snapshots, not a true peak | It is now a per-run peak, sampled every 5 ms during the build, plus the value after search. |
| Query encoding was outside the latency measurement | Added `python -m src.cli query --benchmark N`: encode + search, p50/p95 per stage. |
| The FAISS thread count was never fixed, so latency depended on the machine's core count | Timed queries use `evaluation.cpu_threads` (default 1), and the previous setting is restored afterwards. |
| E6 ran on HNSW only | Runs on exact Flat **and** the configured index, and reports top-1 score, the share of distinct results and the hub share. |
| The loader silently used a prefix of the corpus when the subset manifest was missing | Real exports require the manifest; only mock data may use a prefix. |
| Single-seed std was reported as 0 | Now NaN; `format_mean_std` says "std undefined". |
| LSH/IVF randomness was fixed at seed 42 for every embedding seed | Each index is seeded with its embedding run's seed. |
| Metadata was not validated | Dimension, seed and `normalized=false` are checked against the arrays; real exports must contain the contract keys. |
| No sweeps of IVF `nlist` or HNSW `M` | `e7 --structural`. |
| `encoder.pooling` was ignored (`lstm_last` needed a workaround) | Directory names follow `variant_name()` (`lstm` + `last` → `lstm_last`). |
| `configs/<variant>.yaml` could not be used (no `inherit:` support) | `load_config` resolves `inherit:` chains. |
| The exact Euclidean reference allocated `128 × N × d` floats (13 GB at 100k) | The computation is tiled over queries and corpus (about 32 MB). |
| The LSH build used a per-row Python loop | Buckets are now grouped with one sort per table. |
