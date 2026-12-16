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
- **LSTM + HNSW answers a typed question in 1.38 ms (p50) / 1.93 ms (p95) at 500k questions**, with
  Recall@10 = 0.705. The target is under 50 ms.
- Best encoder at 100k with exact search: LSTM, 0.812 ± 0.010. It is significantly ahead of the GRU (0.793 ± 0.005; paired test p = 0.010).

| Document | Contents |
|---|---|
| [`docs/REPORT.md`](docs/REPORT.md) | **The 4-page report** (submission) |
| [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md) | Full technical report: every method and number in detail |
| [`docs/QUESTIONS.md`](docs/QUESTIONS.md) | Long-form measurements for the seven project questions |
| [`docs/IMPLEMENTATION_GUIDE.md`](docs/IMPLEMENTATION_GUIDE.md) | Code walkthrough |
| [`search/README.md`](search/README.md) | Search engine (Member 2): indexes, benchmarks, E2/E5/E6/E7 |
| [`results/README.md`](results/README.md) | What each results folder contains |

---

## Architecture

The system has two halves that only communicate through files on disk:
- **the encoder side** (Member 1, `src/`) turns text into vectors;
- **the search side** (Member 2, `search/`) finds the nearest vectors.

Work happens in two phases: an **offline** phase that runs once (prepare data, train, encode the whole
corpus, build the index), and an **online** phase that runs per typed question.

```
                              OFFLINE (once per variant and seed)
 ┌───────────────────────┐   ┌───────────────────────┐   ┌──────────────────────────┐   ┌──────────────────────┐
 │ 1. Data               │   │ 2. Text → token IDs    │   │ 3. Siamese training       │   │ 4. Export            │
 │ questions.csv (QQP)   │──►│ tokenizer + train-only │──►│ two copies of ONE encoder │──►│ encode the corpus    │
 │ clean, group dupes,   │   │ vocabulary + frozen    │   │ (shared weights) on       │   │ (10k / 100k / 500k)  │
 │ split 80/10/10,       │   │ GloVe 300d table       │   │ 87,339 labelled pairs,    │   │ → corpus_embeddings  │
 │ pick queries, corpus  │   │                        │   │ contrastive loss          │   │   .npy + ids + meta  │
 └───────────────────────┘   └───────────────────────┘   └──────────────────────────┘   └──────────┬───────────┘
   src/data/                    src/data/tokenizer.py,       src/training/                  src/export.py
                                glove.py                     src/encoders/                         │
                                                                                                    ▼
                                                                                      ┌──────────────────────┐
                                                                                      │ 5. Build the index   │
                                                                                      │ normalise vectors;   │
                                                                                      │ Flat / HNSW / IVF /  │
                                                                                      │ LSH (search/)        │
                                                                                      └──────────┬───────────┘
                              ONLINE (per question)                                              │
 "Is Volkswagen a good  ──► tokenize ──► trained encoder ──► 256-d vector ──► normalise ──► index.search(k=10)
  reliable car?"            (same vocab)  + pooling          (~1.3 ms CPU)                  (0.3–30 ms)
                                                                                                 │
                                                       10 question IDs ──► look up texts ◄───────┘
```

### The parts

| Stage | What it does | Code |
|---|---|---|
| **1. Data** | Cleans the Kaggle file (537,178 questions). Groups duplicates into connected components (union-find) and assigns whole groups to train / validation / test, so no chain of duplicates crosses splits (no leakage). Picks 1,000 validation + 1,000 test queries; their labelled duplicates (3,660) are the ground truth. Builds one ordered corpus list whose first 10k / 100k / 500k entries are the three corpus sizes (nested; answers always included). Runs 15 integrity checks. | `src/data/preprocess.py`, `split.py` |
| **2. Text processing** | Lowercase + tokenize; vocabulary built from training questions only; each token maps to its frozen GloVe 300-d vector (not trained). | `src/data/tokenizer.py`, `glove.py`, `dataset.py` |
| **3. Encoder** | Reads the word vectors of a question and outputs one sentence vector (256-d; BoW 300-d). **BoW**: average of word vectors (no training). **RNN / LSTM / GRU**: 1 recurrent layer, 256 hidden units, packed sequences so padding is ignored. **Transformer**: 2 layers, 4 heads. **Pooling** turns per-token states into one vector: mean, last state, or max. | `src/encoders/` (`bow.py`, `recurrent.py`, `transformer.py`, `pooling.py`) |
| **4. Training** | Siamese setup: both questions of a pair go through the *same* encoder. Contrastive loss pulls duplicates together and pushes non-duplicates at least a margin (1.0) apart. AdamW, early stopping on validation Recall@10, at most 10 epochs. | `src/training/` |
| **5. Export (the file contract)** | Encodes the corpus and queries with the trained model and writes `corpus_embeddings.npy`, `corpus_ids.npy`, query vectors and `metadata.json` (with a `checkpoint_id`) to `artifacts/embeddings/<variant>/seed_<s>/`. This folder is the only thing the search side reads. | `src/export.py` |
| **6. Index** | Normalises vectors to unit length (so cosine = dot = Euclidean ranking) and builds one of: **Flat** (exact, compares with every vector), **HNSW** (navigable graph), **IVF** (k-means clusters, probe a few), **LSH** (random hyperplanes, our NumPy implementation). Query vectors and corpus vectors must come from the same `checkpoint_id`; a mismatch is refused. | `search/flat.py`, `hnsw.py`, `ivf.py`, `lsh.py`, `factory.py`, `loader.py` |
| **7. Evaluation** | Recall@10 (share of each query's labelled duplicates found in its top 10), averaged over the 1,000 test queries and 3 seeds; single-query latency p50/p95 with 1 CPU thread. | `src/evaluation/`, `search/metrics.py`, `search/benchmark.py`, `search/evaluation.py` |
| **8. Experiments** | One script per project question; each changes exactly one part. | `experiments/` (E1, E3, E4, Q2/Q5/Q6/Q7, significance), `search/experiments.py` (E2, E5, E6, E7, live-swap) |
| **End to end** | Wires stages 2–6 together for a typed question (`query`), and runs two encoders side by side (`compare`). | `src/end_to_end.py`, `src/cli.py` |

### How a swap works

Everything is driven by YAML. `configs/base.yaml` holds the shared settings; each variant file is one line
on top of it (e.g. `configs/gru.yaml` = `inherit: base.yaml` + `encoder: {type: gru}`), and any key can be
overridden on the command line (`--override search.index=ivf`). Because of the export contract, the two
kinds of swap cost very differently:
- **encoder or pooling swap**: retrain (or load another checkpoint), re-encode the corpus, rebuild the index;
- **distance, index or index-parameter swap**: only the search side changes; the saved vectors are reused, so it takes seconds.

### Main design decisions

- **Split by duplicate group, not by question**: prevents leakage through chains of duplicates (A≡B, B≡C).
- **Nested corpora (10k ⊂ 100k ⊂ 500k)**: scaling adds only distractors, so recall changes reflect the encoder, not missing answers.
- **Frozen GloVe, fixed loss, fixed budget for all encoders**: the encoder is the only thing that differs between variants (fair comparison).
- **Unit-normalised vectors**: makes all three distances agree and makes the inner-product indexes valid.
- **`checkpoint_id` in every export**: an index built with one encoder cannot silently be queried with another (Q6 shows that gives recall 0.000).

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

# 8. Member 2's runners (same numbers via the search package; E7 is the recall-vs-latency plot, about 7 h on our machine)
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
