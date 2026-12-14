# Similarity Search Engine — Member 2 (Similarity Search & Benchmarking)

High-performance CPU similarity search module retrieving the top-10 semantically nearest questions across up to **500,000 vectors in under 50 ms** using **NumPy** and **FAISS-CPU** (zero PyTorch / Transformers runtime dependencies).

---

## Repository Layout

```text
search/
├── __init__.py
├── base.py              # SearchIndex Protocol, input validation, tie-break & cache helpers
├── loader.py            # Shared artifact & mock loader (supports --artifacts-dir override)
├── metrics.py           # L2 normalization (unit_rows), zero-vector policy, exact NumPy scoring
├── flat.py              # Exact search via FAISS IndexFlatIP / IndexFlatL2 + IndexIDMap2 + cache
├── lsh.py               # Custom Random-Hyperplane LSH implemented from scratch in NumPy
├── ivf.py               # FAISS IndexIVFFlat wrapper (coarse k-means clustering + nprobe)
├── hnsw.py              # FAISS IndexHNSWFlat + IndexIDMap2 wrapper
├── factory.py           # Zero-code-edit YAML config & CLI override -> SearchIndex builder
├── evaluation.py        # ANN Recall@10, subset-aware Semantic Recall@10, 3-seed mean ± std (ddof=1)
├── benchmark.py         # Single-query latency (warmup, perf_counter_ns), build time, RSS/bytes, CSV
├── experiments.py       # Runners & Matplotlib plotters for E2, E5, E6, E7 + live-swap CLI
├── generate_mock.py     # Seeded synthetic corpus/query generator (random & clustered modes)
└── tests/
    ├── test_metrics.py
    ├── test_indexes.py
    ├── test_evaluation.py
    └── test_contract.py
configs/
└── default.yaml         # Default YAML configuration
```

---

## Installation

```powershell
python -m pip install numpy faiss-cpu pandas pyyaml matplotlib pytest psutil
```

Run the full acceptance test suite:

```powershell
python -m pytest -v
```

---

## 1. Mock Data Generation & 10k Smoke Benchmark

Generate a seeded 10k synthetic dataset (`clustered` or `random`, using non-contiguous `1000 + 2*i` int64 IDs and heterogeneous vector norms):

```powershell
python -m search.generate_mock --mode clustered --n 10000 --d 256 --q 200 --seed 42 --out artifacts/mock/10k
```

Run the single-query (`batch_size=1`) latency, memory, and recall benchmark across any index without editing code:

```powershell
# HNSW (default in configs/default.yaml)
python -m search.benchmark --config configs/default.yaml --artifacts-dir artifacts/mock/10k --out results/mock_10k_hnsw.csv

# Swap to Exact Flat, Custom NumPy LSH, or FAISS IVF via --override
python -m search.benchmark --config configs/default.yaml --artifacts-dir artifacts/mock/10k --override search.index=flat --out results/mock_10k_flat.csv
python -m search.benchmark --config configs/default.yaml --artifacts-dir artifacts/mock/10k --override search.index=lsh  --out results/mock_10k_lsh.csv
python -m search.benchmark --config configs/default.yaml --artifacts-dir artifacts/mock/10k --override search.index=ivf  --out results/mock_10k_ivf.csv
```

---

## 2. Real-Embedding Runs (Shared `artifacts/` Contract)

Once Member 1 places precomputed `.npy` embeddings under `artifacts/embeddings/<encoder>/seed_<seed>/` (along with `ground_truth.json` and `subsets/corpus_<N>.npy`):

```powershell
# Single-config benchmark on real embeddings
python -m search.benchmark --config configs/default.yaml --out results/real_hnsw.csv

# Experiment E2: Cosine vs Dot vs Euclidean on raw and unit-normalized vectors
python -m search.experiments e2 --config configs/default.yaml --out-dir results/e2

# Experiment E5: Corpus size scaling (10k, 100k, 500k; optional --include-50k)
python -m search.experiments e5 --config configs/default.yaml --out-dir results/e5

# Experiment E6: Incompatible embedding spaces (Transformer corpus vs GRU queries)
python -m search.experiments e6 --config configs/default.yaml --corpus-encoder transformer --query-encoder gru --out-dir results/e6

# Experiment E7: LSH / IVF / HNSW hyperparameter sweeps & Recall@10 vs Latency Pareto plots
python -m search.experiments e7 --config configs/default.yaml --out-dir results/e7
```

*(Note: `e2`, `e5`, and `e7` also accept `--artifacts-dir artifacts/mock/10k` for standalone mock runs.)*

---

## 3. Live Configuration Swap Demo (Oral Defense)

Run an instant top-10 query demonstration swapping indexes, distance metrics, or hyperparameters live from the terminal:

```powershell
# Default HNSW + Cosine
python -m search.experiments live-swap --config configs/default.yaml --artifacts-dir artifacts/mock/10k

# Swap live to IVF with nprobe=32
python -m search.experiments live-swap --config configs/default.yaml --artifacts-dir artifacts/mock/10k --override search.index=ivf --override search.ivf.nprobe=32

# Swap live to Custom NumPy LSH with Squared Euclidean distance
python -m search.experiments live-swap --config configs/default.yaml --artifacts-dir artifacts/mock/10k --override search.index=lsh --override search.metric=euclidean

# Swap live to Exact Flat
python -m search.experiments live-swap --config configs/default.yaml --artifacts-dir artifacts/mock/10k --override search.index=flat
```
