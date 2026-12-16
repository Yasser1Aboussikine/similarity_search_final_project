# Semantic Similarity Search on Quora Question Pairs: Project Report

**Course:** Big Data Analytics (FA26).
**Report date:** 2026-12-15.
**Measurement status:** every number below was measured on the real QQP data, unless a section says otherwise.

Companion documents:

| Document | Contents |
|---|---|
| [`IMPLEMENTATION_GUIDE.md`](IMPLEMENTATION_GUIDE.md) | **Start here to understand the code:** a guided tour, file by file |
| [`QUESTIONS.md`](QUESTIONS.md) | Measured answers to the seven project questions |
| [`member1.md`](member1.md) | Member 1 command reference |
| `../README.md` | Member 1 specification |
| [`../search/README.md`](../search/README.md) | Member 2 code, commands, and the post-review fixes |

---

## Contents

1. [Goal and system overview](#1-goal-and-system-overview)
2. [Team split and the file contract](#2-team-split-and-the-file-contract)
3. [Data: cleaning, splits, queries and ground truth](#3-data-cleaning-splits-queries-and-ground-truth)
4. [Text processing: tokenizer, vocabulary, GloVe](#4-text-processing-tokenizer-vocabulary-glove)
5. [Sentence encoders](#5-sentence-encoders)
6. [Siamese training](#6-siamese-training)
7. [Evaluation protocol](#7-evaluation-protocol)
8. [Embedding export and integration with the search layer](#8-embedding-export-and-integration-with-the-search-layer)
9. [Search layer (Member 2)](#9-search-layer-member-2)
10. [Results](#10-results)
11. [Testing and verification](#11-testing-and-verification)
12. [Reproducing everything](#12-reproducing-everything)
13. [Limitations, deviations and open items](#13-limitations-deviations-and-open-items)
14. [File map](#14-file-map)

---

## 1. Goal and system overview

**Task.** The user types a question. The system returns the 10 most similar questions from a
corpus of up to 500,000 Quora questions, quickly enough for interactive use (target: under
50 ms per query).

**How it works.** The system turns each question into a fixed-size vector (an *embedding*) using a
learned *sentence encoder*. It stores the corpus embeddings in a *vector index* and answers a
query by nearest-neighbour search over that index.

```
 question text ──► tokenizer ──► frozen GloVe 300d ──► encoder (BoW / RNN / LSTM / GRU / Transformer)
                                                             │  256-d vector (300-d for BoW)
                                                             ▼
 corpus vectors (10k / 100k / 500k) ──► index (Flat / HNSW / IVF / LSH) ──► top-10 IDs ──► Recall@10
```

**Main questions.** The project compares five encoder families and four index types, and asks:
- which representation retrieves true duplicates best;
- what the encoders actually rely on, such as word order and question length;
- what approximate search costs in accuracy and saves in time as the corpus grows.

**Headline results** (test split, 100k corpus, mean ± sample std over seeds 42/43/44):

| | Result |
|---|---|
| Best encoder | **LSTM with mean pooling**, Recall@10 = **0.801 ± 0.010** |
| Runners-up | GRU 0.789, RNN 0.776 |
| GloVe-average baseline | 0.759 |
| Transformer | 0.633 |
| LSTM last-state pooling | 0.604 |
| Latency | **1.85 ms p50 / 2.73 ms p95 end to end at 500k** (typed text → LSTM on CPU → HNSW), Recall@10 0.702. Exact brute force at 500k: 38 / 45 ms. The target is under 50 ms. |

## 2. Team split and the file contract

| | Member 1: representation learning | Member 2: similarity search |
|---|---|---|
| Code | `src/`, `experiments/`, `configs/base.yaml` + variant files | `search/`, `configs/default.yaml` |
| Owns | Data preparation, tokenizer, vocabulary, encoders, training, exact evaluation, embedding export, E1/E3/E4 | Flat/HNSW/IVF/LSH indexes, metrics, benchmarks, E2/E5/E6/E7, live config swap |
| Depends on | PyTorch, FAISS (exact evaluation only) | NumPy, FAISS (no PyTorch) |

**The two halves share files, not code.** Member 1 writes everything under `artifacts/`; Member 2 only reads it.

```
artifacts/
├── corpus.csv                 qid,text       (all indexable questions, in nested-subset order)
├── queries.csv                qid,text,split (1000 validation + 1000 test)
├── ground_truth.json          {"<query qid>": [relevant corpus qids, ...]}
├── split_manifest.json        counts, policies, 15 invariant checks, SHA-256 fingerprints
├── subsets/corpus_{10000,100000,500000}.npy     nested ID prefixes
└── embeddings/<variant>/seed_<s>/
    ├── corpus_embeddings.npy  float32 (N, d), raw, not normalized
    ├── corpus_ids.npy         int64 (N,)
    ├── query_embeddings.npy   float32 (2000, d)
    ├── query_ids.npy          int64 (2000,)
    └── metadata.json          encoder, seed, dim, checkpoint_id, normalized=false, source, sha256 of every array
```

- Vectors are exported **raw**, not normalized. Normalization is a search-time choice made by Member 2.
- Normalizing at search time is what makes experiment E2 (metric comparison) possible.
- The metadata's `checkpoint_id` and fingerprints let the loader refuse to mix incompatible
  embedding spaces. That refusal is the subject of question 6.

## 3. Data: cleaning, splits, queries and ground truth

### 3.1 Source

The source is Kaggle *Quora Question Pairs* (`questions.csv`, SHA-256 `6c821a0b…0f26`).
- 404,351 labelled rows of the form `(qid1, qid2, question1, question2, is_duplicate)`.
- `is_duplicate=1` means the two questions are paraphrases.

### 3.2 Cleaning (`src/data/preprocess.py`)

**Text normalization.** Unicode NFC, trim, and collapse of internal whitespace. Case and punctuation are kept in
the stored text; lowercasing happens only in the tokenizer and in the duplicate-text key.

**A data defect we had to resolve: ID reuse.** The file contains 789,797 distinct question IDs
but only 537,178 distinct texts, and **13,698 IDs are attached to two unrelated questions**. For example:
- qid 902 is both "Is it possible to travel faster than light?" and "Who are all of the Quora employees?";
- qid 907 is both a question about POCSO law and "How do I learn Python?".

The specification's default is to fail on an ID conflict, which would make the dataset
unusable. We implemented a deterministic **`text_identity`** policy instead:
1. Each side of each pair is identified by its *text*.
2. An ID's primary text is the text at its first occurrence, ordered by `(pair_id, side)`.
3. Each text keeps the smallest original ID whose primary text it is. Otherwise it receives a fresh ID above the original range: 11,559 texts got fresh IDs.
4. All 18,901 re-bound occurrences are audited in `data/processed/qid_conflicts.csv`.

The result is **537,178 canonical questions**, matching the commonly cited QQP size. This policy still
needs team or instructor sign-off (see §13).

**Edges.** Pairs are stored as unordered edges `(min qid, max qid)`. Cleaning removed four kinds of edge:

| Removed | Count |
|---|---|
| Invalid rows (empty text) | 2 |
| Self-pairs after text merging (5 of them labelled negative) | 37 |
| Edges with contradictory labels (both 0 and 1 for the same pair) | 10 |
| Repeated identical rows (forward or reversed) | 516 |

After cleaning: **403,776 edges, of which 148,776 are positive**.

### 3.3 Leakage-safe split (`src/data/split.py`)

Duplicate relations are transitive in practice: if A≈B and B≈C, a model that saw A–B and B–C
during training has effectively seen C. A random pair split would therefore leak.

**How the split works:**
1. **Union-find** builds connected components over positive edges only. Every canonical question
   belongs to exactly one group; singletons are groups too. There are 448,102 groups, and the largest has 108 questions.
2. Groups, never individual questions, are assigned to train/validation/test with a seeded
   *largest-deficit greedy* fill. Achieved ratios: **80.0 / 10.0 / 10.0 %** (429,743 / 53,718 / 53,717
   questions).
3. Pairs whose endpoints fall in different partitions are excluded from training (86,519 of them).

### 3.4 Queries and ground truth

From the validation and test partitions, 1,000 + 1,000 queries are chosen by a conservative procedure:
- A query must have at least one positive neighbour.
- Its positives are reserved as *targets*.
- A question adjacent to an already-chosen query cannot itself be a query.
- Queries are never placed in the index, so a query cannot retrieve itself.

**Relevance** is defined by *direct* positive edges only, with no transitive closure.
- 3,660 targets in total.
- 1.88 relevant questions per query on average, maximum 32.
- 39 queries have more than 10 relevant questions, so their Recall@10 can never reach 1.

### 3.5 Nested corpus subsets

There is a single ordered corpus sequence, and the 10k / 100k / 500k subsets are its **prefixes**, so every subset
contains the smaller ones. The order is:
1. all 3,660 targets, so every query has its answers even in the 10k corpus;
2. train questions in the order of a seeded shuffle of train *pairs*;
3. remaining train questions;
4. remaining held-out (non-query) questions.

Step 2 keeps **87,339 labelled training pairs** (51,440 positive and 35,899 negative, covering 96,339
questions) inside the 100k development subset. Filling it with randomly chosen train questions would keep
only about 16k.

**Integrity.** All 15 invariant checks recorded in `split_manifest.json` pass. They cover:
- no group crosses partitions;
- no held-out ID appears in the training pairs;
- queries are outside the index;
- targets are in the smallest subset;
- the subsets are nested and exactly sized;
- query counts and splits are exact.

## 4. Text processing: tokenizer, vocabulary, GloVe

| Component | Choice |
|---|---|
| Tokenizer | Lowercase, NFC, regex `\w+(?:['’]\w+)*\|[^\w\s]`, so "don't" stays one token and punctuation becomes separate tokens |
| Length | At most 64 tokens, truncation keeps the first 64. 457 of 537,178 questions are truncated; no test query is. |
| Special IDs | `<PAD>` = 0, `<UNK>` = 1 |
| Vocabulary | **Train-only**: tokens of the 96,339 questions in `train_pairs.csv` that exist in GloVe. Size 29,474. |
| Word vectors | GloVe 6B 300d (`glove.6B.300d.txt`, SHA-256 `a12599d4…`), **frozen** during training |
| `<PAD>` row | All zeros |
| `<UNK>` row | `default_rng(42).standard_normal(300) × 0.05`, shared by all out-of-vocabulary tokens |
| UNK rate | Train 2.55 %, validation 2.82 %, test 2.85 % |
| Cache | Every question is tokenized once into `token_cache.npz` (flat IDs + offsets + original lengths) |

**Why train-only.** Building the vocabulary from all questions would leak test-split words into
training. The small gap between the train and test UNK rates (2.55 % vs 2.85 %) confirms
that out-of-vocabulary text is not a major factor.

## 5. Sentence encoders

All encoders share the frozen GloVe embedding layer (8,842,200 frozen parameters) and the
padding mask convention (`True` = real token).

| Variant | Architecture | Pooling | Output dim | Trainable params |
|---|---|---|---:|---:|
| `bow` | Masked mean of GloVe vectors, no learned weights | mean | 300 | 0 |
| `rnn` | 1-layer Elman RNN (tanh), hidden 256, packed sequences | mean | 256 | 142,848 |
| `lstm` | 1-layer LSTM, hidden 256, packed sequences | mean | 256 | 571,392 |
| `gru` | 1-layer GRU, hidden 256, packed sequences | mean | 256 | 428,544 |
| `transformer` | Linear 300→256, sinusoidal positions, 2 encoder layers (4 heads, FFN 512, GELU, dropout 0.1), bidirectional attention with key-padding mask | mean | 256 | 1,131,264 |
| `lstm_last` | Same LSTM | **last real hidden state** | 256 | 571,392 |

**Pooling** (`src/encoders/pooling.py`) is mask-aware:
- **mean** averages real tokens only;
- **max** fills padding with −∞ before taking the maximum;
- **last** takes the hidden state at position `length − 1`.

Recurrent encoders use `pack_padded_sequence`, so padding never enters the recurrence. A unit test checks that every
encoder gives the same vector for a sentence alone and inside a padded batch.

**Inference adapter** (`src/encoders/inference.py`): `load_encoder(checkpoint).encode(list_of_texts)`
returns raw float32 vectors.
- It sorts inputs by length into batches and restores the original order afterwards.
- It refuses blank input.
- It refuses to load a checkpoint whose vocabulary fingerprint does not match the vocabulary on disk.

## 6. Siamese training

**Objective.** A *Siamese* setup: one shared encoder `f` embeds both questions of a labelled pair, and
the margin contrastive loss is applied to the Euclidean distance `D = ‖f(q₁) − f(q₂)‖`:

```
L = y · D² + (1 − y) · max(0, m − D)²,   y = 1 for duplicates, margin m = 1
```

This pulls duplicates together and pushes non-duplicates at least `m` apart. It is checked against a
hand-computed value (0.40625) in the tests.

| Hyperparameter | Value (frozen for all variants; nothing tuned on test) |
|---|---|
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 |
| Batch size | 128 pairs |
| Gradient clipping | 1.0 (L2 norm) |
| Epochs | At most 10, early stopping with patience 2 on validation Recall@10 |
| Budget | 40 min wall-clock per variant per seed, including validation and checkpointing |
| Seeds | 42, 43, 44. Each controls weight initialization and data order (per-epoch generator seeded `seed·1000 + epoch`) |
| Training data | The 87,339 train pairs |

**Model selection.**
- Validation Recall@10 (exact cosine, 100k corpus, 1,000 validation queries) is measured at
  epoch 0 (the untrained model) and after every epoch.
- The best epoch is saved as `best.pt`; `latest.pt` keeps the optimizer and RNG state for resuming.
- Non-finite losses or gradients stop the run with an error rather than corrupting it.

**Bookkeeping per run** (`checkpoints/<variant>/seed_<s>/`):
- `train_log.jsonl` (one line per epoch);
- `run_meta.json` (status, stop reason, parameter counts, environment, git commit, source hashes, fingerprints);
- the resolved config.

**What happened** (all 15 neural runs finished with status `complete`, stop reason `patience`):

| Variant | Validation R@10 per epoch (seed 42; epoch 0 = untrained) | Best epochs (42/43/44) | Mean time |
|---|---|---|---:|
| rnn | 0.720 → **0.757** → 0.723 → 0.715 | 1, 2, 1 | 63 s |
| lstm | 0.694 → 0.774 → 0.787 → **0.790** → 0.790 → 0.769 → 0.754 | 4, 3, 2 | 100 s |
| gru | 0.691 → **0.781** → 0.772 → 0.777 | 1, 3, 1 | 76 s |
| transformer | 0.469 → 0.583 → **0.588** → 0.560 → 0.571 | 2, 1, 1 | 125 s |
| lstm_last | 0.518 → **0.600** → 0.589 → 0.593 | 1, 2, 1 | 68 s |

**Observation.** Training loss kept falling every epoch (e.g. LSTM 0.173 → 0.098) while validation
recall peaked after 1–4 epochs. Two causes are likely:
- **Objective mismatch.** The loss works on raw Euclidean distance, but retrieval ranks by cosine.
- **A small labelled set.** There are only 87k pairs, and the models overfit them quickly.

Every run finished far inside the 40-minute budget.

**Note on initialization.** The *untrained* RNN, LSTM and GRU already score about 0.69–0.72, close to BoW. This is because
their input is GloVe and a random recurrent network roughly averages it. The Transformer starts much
lower (0.47) because of its random input projection.

## 7. Evaluation protocol

**Metric.** *Semantic Recall@10* is the fraction of a query's relevant questions that appear in its top 10, averaged over queries:

```
Recall@10(q) = |top10(q) ∩ relevant(q)| / |relevant(q)|
```

**How it is computed:**
- Duplicate IDs in a result list are counted once.
- Queries with an empty relevance list are rejected.
- **Exact cosine** search: FAISS `IndexFlatIP` on L2-normalized copies, with ties broken by ascending ID.

**Split discipline:**
- Model selection and early stopping use **validation** only.
- All reported encoder comparisons and experiments use **test**.
- Hyperparameters were fixed in advance and never changed after looking at test numbers.

**Aggregation.** Results are given as mean ± sample std (ddof = 1) over seeds 42/43/44. BoW is
deterministic: its three seeds are identical, so its std is 0.

**Latency.**
- Single-query timing after warm-up, with one FAISS thread and CUDA synchronization around encoding.
- Split into encode / search / end-to-end, each reported as p50 and p95.

## 8. Embedding export and integration with the search layer

**Export** (`src/export.py`):
1. Encodes the corpus subset and all 2,000 queries with the best checkpoint.
2. Writes arrays through `open_memmap` into a staging directory.
3. Spot-checks 32 random rows by re-encoding them (max abs error about 4 × 10⁻⁷).
4. Publishes by atomic rename.
5. Refuses to overwrite unless `--replace` is given.

BoW seeds 43 and 44 are hardlinks of seed 42's arrays, because BoW is deterministic.

**Validation** (`validate-export`) checks:
- the SHA-256 of every array against the metadata;
- shapes and dtypes;
- that there are no near-zero vectors;
- that the IDs match the subset and query files.

All 18 exports (6 variants × 3 seeds, 100k) pass. 500k exports exist for LSTM seeds 42, 43 and 44, used for question 5 and the end-to-end latency.

**Integration gate.** Member 2's `load_artifacts` + `FlatIndex` on the real LSTM seed-42
export gives test Recall@10 = **0.8019**, identical to Member 1's own evaluator.
Member 2's `benchmark` command reproduces the same 0.8019 on the test split. Before the split fix it
mixed both splits and reported 0.796. It runs every index on the real exports.

## 9. Search layer (Member 2)

All indexes implement one protocol, `build(embeddings, ids)` and `search(queries, k) → (ids, scores)`,
and return real question IDs through FAISS `IndexIDMap2`.

| Index | Implementation | Default parameters |
|---|---|---|
| Flat | FAISS `IndexFlatIP` (cosine/dot) or `IndexFlatL2`, exact | none |
| HNSW | FAISS `IndexHNSWFlat`, graph-based approximate search | M = 32, efConstruction = 200, efSearch = 64 |
| IVF | FAISS `IndexIVFFlat`, k-means coarse quantizer | nlist = 512, nprobe = 16 |
| LSH | From-scratch NumPy random-hyperplane LSH; candidate union over tables, then exact re-ranking | 12 bits × 16 tables |

**Metrics:** cosine, dot or Euclidean, each optionally on unit-normalized vectors, all selected
from YAML or `--override` without code changes (`live-swap`).

**Query splits.** Every search runner takes `--split` and defaults to the **test** split. The
search questions (2, 5, 6, 7) were measured on the test split with `experiments/search_questions.py`,
using Member 2's index classes; the post-review fixes do not change those index algorithms.

**Post-review fixes.** These were applied after the review:
- split selection;
- realistic mock geometry;
- excluded-query reporting;
- per-run peak RSS;
- pinned FAISS threads;
- E6 on Flat as well as HNSW;
- strict subset manifests and metadata checks;
- per-seed index randomness;
- `encoder.pooling` resolution;
- `inherit:` configs;
- structural sweeps.

The full list is in [`search/README.md`](../search/README.md#changes-after-the-code-review).

## 10. Results

### 10.1 Encoder comparison (test, exact cosine, 100k corpus)

| Variant | Validation R@10 | **Test R@10** | Trainable params |
|---|---:|---:|---:|
| lstm | 0.7886 ± 0.0030 | **0.8007 ± 0.0098** | 571,392 |
| gru | 0.7792 ± 0.0021 | 0.7892 ± 0.0156 | 428,544 |
| rnn | 0.7551 ± 0.0108 | 0.7764 ± 0.0092 | 142,848 |
| bow | 0.7534 | 0.7594 | 0 |
| transformer | 0.6066 ± 0.0159 | 0.6326 ± 0.0103 | 1,131,264 |
| lstm_last | 0.5890 ± 0.0114 | 0.6040 ± 0.0117 | 571,392 |

**Reading the table:**
- The gated recurrent models (LSTM, GRU) are best.
- The parameter-free GloVe average is a **strong baseline**: trained RNN beats it by only 1.7 points.
- The Transformer, despite the most parameters, is 17 points behind the LSTM.
- Last-state pooling costs the LSTM 20 points.

**Why the Transformer is weak here.** Its vectors occupy a very narrow cone: two random
corpus questions have cosine **0.995** in its space, compared with 0.22 for the LSTM.

| Encoder | Mean cosine between random corpus questions |
|---|---:|
| lstm | 0.221 |
| gru | 0.594 |
| lstm_last | 0.675 |
| bow | 0.770 |
| rnn | 0.986 |
| transformer | 0.995 |

The RNN is almost as collapsed yet still retrieves well, so cone collapse alone does not explain the
gap. A more likely cause is that a 2-layer Transformer trained from scratch on 87k pairs for 1–2 epochs is under-trained. Attention models are known to need more data than recurrent ones.

### 10.2 Latency (LSTM seed 42, single query, exact Flat, 100k corpus, 200 test queries)

| Device | Encode p50 / p95 | Search p50 / p95 | End-to-end p50 / p95 |
|---|---|---|---|
| CUDA (GTX 1660 Ti) | 2.02 / 3.62 ms | 6.00 / 8.66 ms | 8.26 / 11.57 ms |
| CPU | 1.35 / 2.11 ms | 6.60 / 9.18 ms | 7.99 / 11.06 ms |

- For a single short question, the CPU encodes faster than the GPU, because GPU launch overhead dominates.
- End to end is far below the 50 ms target. For scaling to 500k and HNSW see [`QUESTIONS.md` §5](QUESTIONS.md#q5).

### 10.2b Official target: end-to-end latency at 500k (CPU, 1 FAISS thread, 1,000 test queries)

Measured with `python -m src.cli query --benchmark 1000 --corpus-size 500000`. Each query is timed
from raw text to top-10 IDs: encoding with the LSTM (seed 42) on CPU, then search with Member 2's index.

| Index | Recall@10 | Encode p50 / p95 | Search p50 / p95 | **End-to-end p50 / p95** |
|---|---:|---|---|---|
| HNSW (M 32, efSearch 64) | 0.702 | 1.29 / 1.93 ms | 0.55 / 0.84 ms | **1.85 / 2.73 ms** |
| Flat (exact) | 0.730 | 1.69 / 2.27 ms | 36.2 / 42.8 ms | **38.0 / 44.7 ms** |

- Both meet the 50 ms goal at 500k.
- Brute force has only about 5 ms of headroom at p95 on one core, and would miss the goal at around 600k+.
- HNSW is about 20× faster for 2.8 points less recall.
- Raw outputs: `results/member1/end_to_end/`.

### 10.3 Experiments

The full answers, with method, tables and interpretation, are in [`QUESTIONS.md`](QUESTIONS.md). The short version:

| Question | Short answer |
|---|---|
| Q1 Word shuffle | BoW drops 0; RNN 2.5 pp; Transformer 4.7 pp; GRU 7.5 pp; LSTM 9.6 pp. The best models rely most on order. |
| Q2 Metrics | On unit vectors cosine, dot and Euclidean give the same top-10 lists. On raw vectors only cosine is unchanged; dot and Euclidean diverge depending on norm spread. |
| Q3 Length | The Transformer is separated at every length. The recurrent models separate only past 16 tokens, where GRU leads. |
| Q4 Pooling | Mean pooling beats last state everywhere; the gap grows from 15 pp (short) to 33 pp (17+ tokens). |
| Q5 Scaling | Over 3 seeds, per 10× data: Flat search latency grows about 10× (31.7 ± 2.5 ms p50 at 500k). HNSW search latency grows about 1.7× (0.46 ms at 500k), but its build time grows about 35× (163 s) and it uses 26 % more memory. |
| Q6 Incompatible spaces | GRU queries on a Transformer index give Recall@10 = 0.000. Same dimension, no error, meaningless results. |
| Q7 Approximate index | Yes. LSTM wins under HNSW at every efSearch, and its lead grows to 11 pp at efSearch 8. Under IVF it ties with GRU. LSH flips the ranking only because it degenerates into brute force on clustered encoders (up to 99,998 of 100,000 candidates). |

Plots:
- `results/member1/e1_word_shuffle/`, `e3_length_buckets/`, `e4_pooling/`;
- search-question CSVs in `results/member1/questions/`.

## 11. Testing and verification

`pytest -q` runs **90 tests**: 45 for Member 1 and 45 for Member 2 (including 16 regression tests for the post-review fixes). All pass on CPU in about 30 s, using a
synthetic QQP fixture, so no real data is needed.

**What the tests cover:**
- cleaning (duplicates, conflicts, ID reuse, Unicode);
- split invariants and reproducibility;
- the tokenizer contract;
- the train-only vocabulary;
- the PAD/UNK rows;
- pooling (hand-computed values);
- per-encoder padding invariance;
- Transformer masking, positions and bidirectionality;
- Siamese weight sharing;
- loss reference values;
- a training-overfit check;
- budget stopping with a fake clock;
- resume from `latest.pt`;
- checkpoint fingerprint rejection;
- recall rules;
- exact search tie-breaking;
- the export contract, corruption detection and refusal to overwrite;
- Member 2 loader compatibility;
- E1 shuffle invariance for BoW;
- length-bucket boundaries;
- the CLI;
- end-to-end query (typed text → encoder → Member 2 index) and refusal of corpus vectors from another checkpoint;
- a full end-to-end smoke pipeline.

**Smoke pipeline** (`python -m src.cli smoke`): runs the whole system (prepare, train 6 variants ×
2 seeds, export, validate, Member 2 Flat cross-check, E1/E3/E4) on synthetic data in a few
minutes. All outputs are labelled `source: synthetic`.

## 12. Reproducing everything

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
$py = ".venv\Scripts\python.exe"

# Inputs: data/raw/questions.csv (Kaggle QQP) and data/raw/glove.6B.300d.txt
& $py -m pytest -q
& $py -m src.cli prepare-data  --config configs/base.yaml
& $py -m src.cli prepare-vocab --config configs/base.yaml
& $py -m src.cli run-all --device cuda --seeds 42 43 44 --export-size 100000   # train + export + E1/E3/E4, about 40 min
& $py -m src.cli export --config configs/lstm.yaml --seed 42 --corpus-size 500000 --device cuda --replace
& $py -m experiments.search_questions --questions q2 q6 q7 --seeds 42 43 44
& $py -m experiments.search_questions --questions q5 --seeds 42
& $py -m src.cli query --config configs/lstm.yaml --seed 42 --corpus-size 500000 --benchmark 1000   # official end-to-end latency
& $py -m src.cli query --config configs/lstm.yaml --seed 42 --text "How do I learn Python?"          # live demo
```

**Environment.**
- Python 3.11, torch 2.14.1+cu126, faiss-cpu 1.16.1, numpy 2.4.6.
- Windows 11, NVIDIA GTX 1660 Ti (6 GB), 32 GB RAM.
- Every run records its environment, git commit and source-file hashes in `run_meta.json`.

**Determinism.**
- Splits, queries and subsets are byte-identical across runs; their SHA-256 fingerprints are in the manifest.
- Training is seeded. GPU kernels may introduce small nondeterminism, which is why results are reported over 3 seeds.

## 13. Limitations, deviations and open items

1. **ID-reuse policy (`text_identity`).** This is a necessary deviation from the spec's fail-on-conflict default and needs sign-off.
2. **Pair-aware corpus fill.** Uses the spec's suggested option. It means the 100k corpus is train-heavy; held-out non-query questions appear only from about 430k onward.
3. **Relevance = direct positive edges only.** QQP labels are incomplete, so some retrieved paraphrases are unlabelled true duplicates and count as misses. Absolute recall is therefore a lower bound.
4. **Short training.** Every model early-stopped within 4 epochs.
   - The contrastive loss on raw Euclidean distance does not match cosine retrieval.
   - A cosine-based loss or in-batch negatives would probably help, especially the Transformer.
   - The hyperparameters were frozen by the spec, so any such change must be a separate, labelled variant.
5. **500k exports cover the LSTM only** (3 seeds). The other variants were not exported at 500k, because Q5 concerns index scaling, not encoders.
6. **Member 2 review findings: resolved.**
   - All items are fixed and covered by `search/tests/test_fixes.py`; see `search/README.md`.
7. **The 33+ token bucket is empty** in the test queries (longest is 31 tokens), so long-question claims rest on 103 queries of 17–31 tokens.

## 14. File map

```
configs/        base.yaml (shared) + bow/rnn/lstm/gru/transformer/lstm_last/lstm_max.yaml; default.yaml (Member 2)
src/
  config.py     YAML inheritance, overrides, variant names, paths
  utils.py      hashing, atomic writers, seeding, environment capture
  data/         preprocess.py, split.py, tokenizer.py, glove.py, dataset.py
  encoders/     pooling.py, base.py, bow.py, recurrent.py, transformer.py, factory.py, inference.py
  training/     loss.py, siamese.py, trainer.py
  evaluation/   encoder_eval.py (exact cosine, semantic recall, latency)
  export.py     embedding export + validation
  smoke.py      synthetic end-to-end pipeline
  cli.py        prepare-data, prepare-vocab, train, evaluate, export, validate-export, experiment, smoke, info, run-all
experiments/    common.py, word_shuffle.py (E1), length_buckets.py (E3), pooling_comparison.py (E4),
                search_questions.py (Q2/Q5/Q6/Q7 on the test split)
  end_to_end.py encoder + Member 2 index, live query and end-to-end latency (`src.cli query`)
search/         Member 2: flat.py, hnsw.py, ivf.py, lsh.py, metrics.py, loader.py, benchmark.py, experiments.py, README.md
tests/          Member 1 tests (+ search/tests for Member 2)
docs/           PROJECT_REPORT.md (this file), QUESTIONS.md, member1.md
```
