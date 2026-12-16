# Semantic Search Engine on Quora Question Pairs

This is a "find similar questions" engine over up to 500,000 Quora questions. It is built from
interchangeable parts:

| Part | Options |
|---|---|
| **Encoder** | BoW, RNN, LSTM, GRU, Transformer |
| **Sentence vector** | mean, last or max pooling |
| **Distance** | cosine, dot or Euclidean |
| **Index** | brute force, random-hyperplane LSH, FAISS IVF or HNSW |

Every part can be swapped with a one-line config change, and each part's effect on quality and speed is measured.

**Result:**
- **LSTM + HNSW answers a typed question in 1.85 ms (p50) / 2.73 ms (p95) at 500k questions**, with
  Recall@10 = 0.70. The target is under 50 ms.
- Best encoder at 100k with exact search: LSTM, 0.801 ± 0.010. It is statistically tied with the GRU (0.789 ± 0.016).

| Document | Contents |
|---|---|
| [`docs/REPORT.md`](docs/REPORT.md) | **The 4-page report** (submission) |
| [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) | Full technical report: every method and number in detail |
| [`docs/QUESTIONS.md`](docs/QUESTIONS.md) | Long-form measurements for the seven project questions |
| [`docs/IMPLEMENTATION_GUIDE.md`](docs/IMPLEMENTATION_GUIDE.md) | Code walkthrough |
| [`search/README.md`](search/README.md) | Search engine (Member 2): indexes, benchmarks, E2/E5/E6/E7 |
| [`results/README.md`](results/README.md) | What each results folder contains |

---

## 1. Setup

**Environment:**
- Tested with Python 3.11, Windows 11, an NVIDIA GTX 1660 Ti (6 GB) and 32 GB RAM.
- Everything except training runs on CPU.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126   # or CPU torch
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
$py = ".venv\Scripts\python.exe"
& $py -m pytest -q          # 90+ tests, CPU only, about 1 min, no real data needed
```

On Linux or WSL, use `.venv/bin/python` instead.

**Data:** place two files in `data/raw/`. Neither is committed to git.

| File | Source | SHA-256 |
|---|---|---|
| `questions.csv` | Kaggle *Quora Question Pairs* (`id, qid1, qid2, question1, question2, is_duplicate`; 404,351 rows) | `6c821a0b8f6eec15eba08ffe24969c35dc414ad21372c845069d0e0d5ccd0f26` |
| `glove.6B.300d.txt` | Stanford GloVe, extracted from <https://nlp.stanford.edu/data/glove.6B.zip> (zip SHA-256 `6471382c…c837`) | `a12599d41e3589c7160be27fffe5b0080eccd0f0c75f46666c59f90188093c40` |

**Disk:** about 7 GB in total.
- Raw data: 1.1 GB.
- 100k exports of 7 variants × 3 seeds: 2.3 GB.
- 500k LSTM exports: 1.5 GB.
- Checkpoints: under 0.1 GB.

---

## 2. Reproduce every number

All commands run from the repository root. Seeds are 42, 43 and 44, and every split is fixed by `split_seed: 42`.

```powershell
# 1. Data: cleaning, leakage-safe split, 1,000 + 1,000 queries, ground truth, nested 10k/100k/500k subsets (~3 min)
& $py -m src.cli prepare-data  --config configs/base.yaml
& $py -m src.cli prepare-vocab --config configs/base.yaml

# 2. Train all 7 variants x 3 seeds, export 100k embeddings, run E1/E3/E4 (~45 min on a GTX 1660 Ti)
& $py -m src.cli run-all --device cuda --seeds 42 43 44 --export-size 100000

# 3. 500k exports of the LSTM, for the scaling and latency runs (~1 min each)
foreach ($s in 42, 43, 44) { & $py -m src.cli export --config configs/lstm.yaml --seed $s --corpus-size 500000 --device cuda --replace }

# 4. Search questions on the test split (Q2, Q6, Q7 ~1 h; Q5 ~15 min)
& $py -m experiments.search_questions --questions q2 q6 q7 --seeds 42 43 44
& $py -m experiments.search_questions --questions q5 --seeds 42 43 44

# 5. Confidence intervals and paired comparisons between encoders (seconds)
& $py -m experiments.significance

# 6. Official latency target: typed text -> encoder -> index, 1,000 test queries at 500k (~5 min)
& $py -m src.cli query --config configs/lstm.yaml --seed 42 --corpus-size 500000 --benchmark 1000
& $py -m src.cli query --config configs/lstm.yaml --seed 42 --corpus-size 500000 --benchmark 1000 --override search.index=flat

# 7. Report figures and the 4-page PDF (needs `pip install markdown` and Chrome or Edge)
& $py -m experiments.report_figures
& $py docs/build_report_pdf.py

# 8. Member 2's runners (same numbers via the search package; E7 is the recall-vs-latency plot, ~3-4 h)
foreach ($v in "bow","rnn","lstm","gru","transformer","lstm_last","lstm_max") { & $py -m search.experiments e2 --config configs/$v.yaml --seeds 42 43 44 --out-dir results/search/e2/$v }
& $py -m search.experiments e5 --config configs/lstm.yaml --seeds 42 43 44 --out-dir results/search/e5
& $py -m search.experiments e6 --config configs/base.yaml --corpus-encoder transformer --query-encoder gru --seeds 42 43 44 --out-dir results/search/e6
& $py -m search.experiments e7 --config configs/base.yaml --seeds 42 43 44 --out-dir results/search/e7
```

### Where each number comes from

| Number in the report | Command (step) | Output |
|---|---|---|
| Split counts, 15 integrity checks | 1 | `artifacts/split_manifest.json` |
| Recall@10 per encoder (validation / test, mean ± std) | 2 | `checkpoints/<variant>/seed_<s>/run_meta.json`, `results/member1/run_all_log.json` |
| 95 % CIs, paired encoder comparisons | 5 | `results/member1/significance/` |
| Q1 word shuffle | 2 (E1) | `results/member1/e1_word_shuffle/` |
| Q2 cosine / dot / Euclidean | 4 (or 8: E2) | `results/member1/questions/q2_*.csv`, `results/search/e2/` |
| Q3 length buckets | 2 (E3) | `results/member1/e3_length_buckets/` |
| Q4 mean / last / max pooling | 2 (E4) | `results/member1/e4_pooling/` |
| Q5 10k → 500k scaling | 4 (or 8: E5) | `results/member1/questions/q5_*.csv`, `results/search/e5/` |
| Q6 Transformer index + GRU queries | 4 (or 8: E6) | `results/member1/questions/q6_*.csv`, `results/search/e6/` |
| Q7 approximate index, recall vs latency | 4 (or 8: E7) | `results/member1/questions/q7_*.csv`, `results/search/e7/` |
| End-to-end latency at 500k (< 50 ms) | 6 | `results/member1/end_to_end/` |
| Figures 1–2 and `docs/REPORT.pdf` | 7 | `docs/figures/`, `docs/REPORT.pdf` |

**Reproducibility:**
- Splits and subsets are byte-identical across machines; SHA-256 fingerprints are in the manifest.
- Every training run records its config, environment, git commit and source hashes in `run_meta.json`.
- GPU training can differ in the last digits between machines, which is one reason everything is reported over 3 seeds.

---

## 3. Swap any part: one line of config

Each variant has one config file in `configs/`:
- `bow.yaml`, `rnn.yaml`, `lstm.yaml`, `gru.yaml` and `transformer.yaml`;
- `lstm_last.yaml` and `lstm_max.yaml` for the pooling variants.

All of them inherit `configs/base.yaml`. Any key can be overridden on the command line:

| Swap | How |
|---|---|
| Encoder | `--config configs/gru.yaml` |
| Pooling (LSTM) | `--config configs/lstm_last.yaml` or `configs/lstm_max.yaml` |
| Distance | `--override search.metric=dot` (or `euclidean`, `cosine`); `--override search.normalize=false` for raw vectors |
| Index | `--override search.index=lsh` (or `flat`, `ivf`, `hnsw`) |
| Index parameters | `--override search.hnsw.ef_search=16`, `search.ivf.nprobe=32`, `search.lsh.n_bits=16` |
| Corpus size | `--corpus-size 10000` / `100000` / `500000` |

---

## 4. Live demos (defense)

```powershell
# Side by side: one question, top 5 from two encoders (exact search, so only the encoder differs).
# --qid uses a test/validation query and marks its labelled duplicates with *.
& $py -m src.cli compare --configs configs/lstm.yaml configs/bow.yaml --qid 758
& $py -m src.cli compare --configs configs/lstm.yaml configs/gru.yaml --text "How can I improve my English speaking?"

# Type a question: encoder + index, with per-stage latency
& $py -m src.cli query --config configs/lstm.yaml --seed 42 --text "How do I learn Python?"

# Live swap requested by the examiner (index, distance, parameters), on precomputed test-query vectors
& $py -m search.experiments live-swap --config configs/lstm.yaml --override search.index=ivf --override search.ivf.nprobe=32
& $py -m search.experiments live-swap --config configs/gru.yaml --override search.index=lsh --override search.metric=euclidean
```

---

## 5. Repository layout

```
configs/      base.yaml + one file per variant; default.yaml (search package defaults)
src/          data/ (cleaning, split, tokenizer, GloVe), encoders/, training/, evaluation/, export.py, end_to_end.py, cli.py
experiments/  E1 word shuffle, E3 length buckets, E4 pooling, search_questions.py (Q2/Q5/Q6/Q7), significance.py
search/       indexes (flat, hnsw, ivf, lsh), metrics, loader, benchmark, experiments (E2/E5/E6/E7, live-swap)
tests/        Member 1 tests;  search/tests/: Member 2 tests
results/      small CSV/JSON/PNG summaries (large per-query files stay local)
docs/         REPORT.md (4 pages), PROJECT_REPORT.md, QUESTIONS.md, IMPLEMENTATION_GUIDE.md, member1.md, SPEC_MEMBER1.md
```

Not in git (regenerable or third-party): `data/`, `artifacts/`, `checkpoints/`, `*.npy` and per-query results.
