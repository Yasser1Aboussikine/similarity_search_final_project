# Implementation guide: how the code works

This is a guided tour of the **code**. [`PROJECT_REPORT.md`](PROJECT_REPORT.md) presents the results, and
[`QUESTIONS.md`](QUESTIONS.md) answers the seven project questions. Read this guide with the code
open beside it. Every section names the files and functions to look at.

**Suggested reading order (about 2 hours):**
- §1 the big picture;
- §2 how one question travels through the system;
- then §3–§9 in order, opening each file as it comes up;
- §10 for oral-exam practice.

---

## 1. The big picture

The system answers one request: *given a new question, return the 10 most similar questions out of up
to 500,000, in under 50 ms.* It has two halves that only communicate through files.

```
            MEMBER 1  (src/, experiments/)                       MEMBER 2  (search/)
 ┌──────────────────────────────────────────────┐      ┌───────────────────────────────────┐
 │ questions.csv (Kaggle QQP)                   │      │                                   │
 │   → clean → split → tokenize → GloVe vocab   │      │ loader.py: read + verify files    │
 │   → train encoder (Siamese, contrastive)     │      │ flat / hnsw / ivf / lsh indexes   │
 │   → encode corpus + queries ──────────────── │─────►│ benchmark.py, experiments.py      │
 │        artifacts/embeddings/<variant>/seed_s │files │ (Recall, latency, memory, E2–E7)  │
 └──────────────────────────────────────────────┘      └───────────────────────────────────┘
                      ▲                                                   │
                      └──── src/end_to_end.py: typed text → encoder → index (live demo) ◄┘
```

**Why use files instead of a shared code base?**
- Each member can work and test alone. Member 2 developed against synthetic "mock" vectors before any model existed.
- `search/` never imports `src/`, so the search engine runs with NumPy and FAISS only, with no PyTorch.

**Two kinds of recall run through the whole project:**

| Name | Question it answers | Compared against |
|---|---|---|
| **Semantic Recall@10** | Did we find the *true duplicates* (human labels)? | `ground_truth.json` |
| **ANN Recall@10** | Did the approximate index find the same top 10 as exact search? | exact Flat search on the same vectors |

Semantic recall measures the **encoder** (plus any index loss). ANN recall measures only the **index**.

---

## 2. Following one question end to end

Example: you type `How do I learn Python?` into `python -m src.cli query ... --text "How do I learn Python?"`.

| Step | What happens | Code |
|---|---|---|
| 1 | The CLI loads the config (`configs/lstm.yaml`, which inherits `base.yaml`) and calls `main_query` | `src/cli.py: cmd_query`, `src/config.py: load_config` |
| 2 | The trained LSTM is loaded from `checkpoints/lstm/seed_42/best.pt`, and the frozen GloVe table from `data/processed/vocab/` | `src/encoders/inference.py: load_encoder` |
| 3 | The corpus vectors exported from that same checkpoint are loaded, and their `checkpoint_id` must match the encoder's | `src/end_to_end.py: build_system`, `search/loader.py: load_artifacts` |
| 4 | An HNSW index is built over the corpus vectors (once, at startup) | `search/factory.py: build_index_from_config`, `search/hnsw.py: build` |
| 5 | The text is lowercased and split into tokens: `["how","do","i","learn","python","?"]` | `src/data/tokenizer.py: tokenize` |
| 6 | Tokens become vocabulary IDs. An unknown word becomes `<UNK>`; text is cut at 64 tokens | `Tokenizer.encode` |
| 7 | IDs → 300-d GloVe vectors → LSTM → 6 hidden states (256-d) → **mean** → one 256-d vector | `src/encoders/recurrent.py: forward`, `pooling.py: pool` |
| 8 | The vector is L2-normalized (cosine metric), and HNSW walks its graph to the nearest 10 | `search/hnsw.py: search`, `search/metrics.py` |
| 9 | Internal row numbers are mapped back to real question IDs (`IndexIDMap2`) | `search/hnsw.py` |
| 10 | IDs → text via `artifacts/corpus.csv`, printed with scores and timings | `src/end_to_end.py: run_queries` |

The measured times at 500k are about 1.3 ms to encode, 0.5 ms to search and 1.9 ms end to end.

---

## 3. Data preparation (`src/data/`)

Run with `python -m src.cli prepare-data` and then `prepare-vocab`.

### 3.1 Cleaning: `preprocess.py: clean_qqp`
- Input: Kaggle `questions.csv` (pairs: `qid1, qid2, question1, question2, is_duplicate`).
- Text cleaning is deliberately light: Unicode NFC, trimming, and collapsing repeated spaces.
  - Punctuation, numbers and negation are kept ("not" changes meaning).
- **Canonical questions:** the same text, ignoring case, becomes one question with one ID.
- **The ID-reuse problem.** The Kaggle file reuses 13,698 IDs for *different* texts.
  - With `id_conflict_policy: text_identity`, each distinct text gets its own ID.
  - The alternative `error` stops the run instead.
  - This is the deviation that needs team sign-off.
- **Edges:** each pair is stored once as `(min, max)`.
  - Self-pairs are dropped.
  - Pairs labelled both duplicate and non-duplicate are dropped and logged, never guessed.
- Outputs: `data/processed/questions.csv`, `pairs.csv`, `qid_mapping.csv` and `cleaning_report.json`.

### 3.2 Leakage-safe splits: `split.py: build_splits`
This is the most important correctness step. Read the module docstring at the top of `split.py`.
1. **Connected components.** Questions are linked by *positive* (duplicate) edges into groups.
   - If A≡B and B≡C, then A, B and C form one group.
   - `connected_components` uses union-find.
2. **Whole groups go to one split:** train, validation or test, at about 80/10/10.
   - A paraphrase of a test question can therefore never appear in training. Without this, test recall would be inflated.
3. **Queries:** `select_queries` picks 1,000 validation and 1,000 test queries.
   - Each needs at least one direct duplicate, and that duplicate is *reserved* as a target in the corpus.
   - No query is another query's answer.
4. **One ordered corpus sequence.** It contains all targets first, then training questions (pair-aware), then the rest.
   - The 10k, 100k and 500k corpora are **prefixes** of this one list, so 10k ⊂ 100k ⊂ 500k.
   - Every query's answers are therefore present at every corpus size.
5. **Training pairs** are the labelled pairs with both questions in the train split *and* in the 100k corpus.
6. 15 invariant checks run (`_run_checks`), for example "no query is in the corpus". All randomness
   comes from `split_seed` via `SeedSequence.spawn`, so the split is identical on every machine.
- Outputs: `artifacts/queries.csv`, `corpus.csv`, `ground_truth.json`, `subsets/corpus_*.npy`
  and `split_manifest.json` (with SHA-256 fingerprints).

### 3.3 Tokenizer and vocabulary: `tokenizer.py`, `glove.py`
- `tokenize` uses a regex word/punctuation split on lowercased text. No stemming.
- `glove.py: build_vocab_and_table`:
  - The vocabulary contains words seen in the **training questions only**, so there is no peeking at test words.
  - Each word gets its GloVe 300-d vector. Words not in GloVe share one `<UNK>` row, and `<PAD>` = 0.
  - The table (29,474 × 300 = 8.8M numbers) is **frozen**: it is never trained.
- `TokenCache` pre-tokenizes every question once and stores the result as flat arrays plus offsets, so training doesn't re-tokenize.

---

## 4. The encoders (`src/encoders/`)

All encoders share one interface (`base.py: SentenceEncoder`):

```
forward(token_ids: B×T long, valid_mask: B×T bool) → B×d float vectors   (raw, NOT normalized)
```
- Batches are **right-padded** to the longest sentence, and `valid_mask` is True for real tokens.
- Every encoder starts with `nn.Embedding.from_pretrained(glove, freeze=True)`.

| File | Encoder | What happens inside | Trainable params |
|---|---|---|---:|
| `bow.py` | BoW | mean of the GloVe vectors of the real tokens | 0 |
| `recurrent.py` | RNN / LSTM / GRU | one layer, hidden 256, unidirectional; uses **packed sequences** | 143k / 571k / 429k |
| `transformer.py` | Transformer | Linear 300→256 + sinusoidal positions → 2 layers (4 heads, FFN 512, GELU) with a padding mask | 1.13M |

**Key details to understand and explain:**
- **Packed sequences** (`pack_padded_sequence`) make the RNN stop at each sentence's real length.
  - Without packing, `last` pooling would read the state after padding tokens.
  - With packing, padding never influences the result. A test checks this: the same sentence padded differently gives the same vector.
- **Pooling** (`pooling.py: pool`) turns T token states into one vector:
  - `mean`: the average over real tokens only (padding is zeroed and the sum is divided by the true length);
  - `last`: the state at position `length-1`, the last *real* token;
  - `max`: an element-wise max, with padding set to −∞ first.
- **Transformer padding mask:** `src_key_padding_mask=~valid_mask` (PyTorch wants True = *ignore*).
  Attention is bidirectional, so every token sees the whole sentence.
- **BoW has no learned weights.** All three seeds are therefore the same model: identical
  checkpoint ID, and exports stored as hardlinks. That is why BoW's std across seeds is 0.
- `factory.py: build_encoder` maps `encoder.type` and `pooling` from the config to a class.
- `inference.py: Encoder.encode(texts)` is the adapter used everywhere after training:
  1. tokenize;
  2. sort by length (for efficient batches);
  3. pad and run the model;
  4. restore the original order;
  5. return float32 NumPy.

---

## 5. Training (`src/training/`)

### 5.1 Siamese network: `siamese.py`
- **One** encoder is applied to both questions of a pair, so the weights are shared (`SiameseEncoder.forward`).
- Sharing guarantees that both questions land in the *same* vector space. That is what makes search possible later.

### 5.2 Contrastive loss: `loss.py: contrastive_loss`
```
D = ||z1 − z2||                      (Euclidean distance between the two sentence vectors)
L = y · D²  +  (1 − y) · max(0, m − D)²        m = margin = 1.0
```
- Duplicates (y = 1) are pulled together (D → 0).
- Non-duplicates (y = 0) are pushed apart, but only until they are at least `m` apart; beyond that they cost nothing.
- **Known mismatch:** training uses *raw Euclidean* distance, but search uses *cosine*. This is why some
  models "collapse" into a narrow cone (report §10.1) and is the main suggested improvement.

### 5.3 The loop: `trainer.py: train_variant`
Each epoch runs these steps:
1. AdamW (lr 1e-3, weight decay 1e-4) with gradient clipping at 1.0, over the training pairs in batches of 128.
2. **Validation:** the validation queries are encoded and searched *exactly* against a fixed development corpus, and semantic Recall@10 is computed.
3. If recall improved, `best.pt` is saved. `latest.pt` is always saved, so a crash can resume.
4. **Early stopping:** stop after 2 epochs without improvement (`patience: 2`), or at 10 epochs.
5. **Time budget:** 40 minutes per seed. The loop stops early enough to afford one more validation pass.

Other details:
- Epoch 0 is the untrained model's validation score, kept as a baseline.
- Checkpoints store only the *trainable* weights plus a `checkpoint_id` (SHA-256 of the weights).
  The frozen GloVe table is re-loaded from `data/processed/vocab/` and verified by fingerprint.
- Output: `checkpoints/<variant>/seed_<s>/{best.pt, latest.pt, run_meta.json, train_log.jsonl}`.
- BoW skips all of this (no optimizer). It only gets a validation score.

---

## 6. Evaluation (`src/evaluation/encoder_eval.py`)

- `exact_cosine_search`: unit-normalizes vectors, then runs FAISS `IndexFlatIP` (an exact dot product).
  - It refuses queries that are inside the corpus.
  - Ties are broken by smaller ID (`np.lexsort`), so results are deterministic.
- `semantic_recall_at_k`: for each query, recall = (relevant items found in the top 10) / (number of relevant items). The result is the mean over queries.
- `measure_latency`: single-query timing for encode, search and end to end, after warmup, with 1 FAISS thread.
- `evaluate` (called by `python -m src.cli evaluate`) writes `results/member1/eval/...`.

---

## 7. Export: the contract between the two halves (`src/export.py`)

`export_variant` encodes the corpus (10k, 100k or 500k) and the 2,000 queries, then writes:

```
artifacts/embeddings/<variant>/seed_<s>/
  corpus_embeddings.npy  float32 (N, d)  raw vectors
  corpus_ids.npy         int64 (N,)      real question IDs, same order
  query_embeddings.npy   float32 (2000, d)
  query_ids.npy          int64 (2000,)
  metadata.json          encoder, seed, dimension, checkpoint_id, normalized=false, sha256 of each array
```

**Safety mechanisms:**
- Writes go to a staging folder and are then renamed in one step (`_publish`), so a crash never leaves a half-written export.
- `check_matrix` scans for NaN, Inf and all-zero rows.
- `validate_export` (`python -m src.cli validate-export`) re-checks the SHA-256 of each array and the IDs against the subset files.
- Vectors are **not normalized**, so Member 2 can compare raw and normalized metrics (E2 / Q2).

---

## 8. The search engine (`search/`)

### 8.1 One interface, four indexes: `base.py: SearchIndex`
```
build(embeddings (N,d), ids (N,))           search(queries (Q,d), k) → (ids (Q,k), scores (Q,k))
```
The `ids` are **real question IDs**, not row numbers. FAISS internally numbers rows 0..N−1; the
`faiss.IndexIDMap2` wrapper translates them back. If it were missing, everything would still run but
return wrong answers. The mock data uses non-contiguous IDs (1000, 1002, …) precisely to catch this.

| Index | File | Idea | Knobs (default) | Speed / accuracy trade-off |
|---|---|---|---|---|
| **Flat** | `flat.py` | Compare the query with *every* vector (`IndexFlatIP` / `IndexFlatL2`) | none | exact; time grows linearly with N |
| **HNSW** | `hnsw.py` | A layered "small-world" graph; greedy walk from the top layer down to the nearest nodes | `M` 32 links per node, `efConstruction` 200, `efSearch` 64 | larger `efSearch` means more accurate and slower; costly to build |
| **IVF** | `ivf.py` | k-means splits the space into `nlist` cells; search only the `nprobe` nearest cells | `nlist` 512, `nprobe` 16 | larger `nprobe` means more accurate and slower; needs a training step (k-means) |
| **LSH** | `lsh.py` | Random hyperplanes; each gives one bit (which side?). Similar vectors share bits, so they share buckets | 12 bits × 16 tables | more bits give smaller buckets (faster, less recall); more tables give more recall |

**LSH in a few lines** (written from scratch in NumPy, see the docstring at the top of `lsh.py`):
1. Draw `n_tables × n_bits` random Gaussian hyperplanes, seeded with the embedding seed.
2. Each vector's signature in a table is the sign of its dot product with each hyperplane, so 12 bits become an integer key.
3. **Build:** put every corpus row in the bucket for its key, in every table.
4. **Search:** collect the union of the query's buckets over all tables (the candidates), then re-rank the candidates *exactly*.
5. Two vectors at angle θ agree on one bit with probability `1 − θ/π`. Requiring all 12 bits makes buckets selective; 16 tables give 16 chances to meet.
6. Weakness seen in Q7: when an encoder puts all vectors in a narrow cone (e.g. the Transformer), almost everything falls in the same buckets. LSH then re-ranks nearly the whole corpus and is slower than Flat.

### 8.2 Metrics: `metrics.py`
- `cosine`: normalize, then inner product.
- `dot`: raw inner product (long vectors win).
- `euclidean`: L2 distance.
- `normalize: true/false` applies to every metric. On unit vectors all three give the **same ranking**: ‖a−b‖² = 2 − 2·cos.
- `exact_score_matrix` is the NumPy reference that the tests use to check FAISS. Its Euclidean branch is tiled to bound memory.

### 8.3 Loading the files: `loader.py: load_artifacts`
- It finds the folder from `variant_name(config)`: `lstm` with `pooling: last` gives `lstm_last`.
- It slices to the corpus size using `subsets/corpus_<N>.npy`. For real data, a missing manifest is an error.
- It keeps only the requested query split: **test by default**; validation is for tuning only.
- It checks `metadata.json` against the arrays (dimension, seed, `normalized=false`, required keys).
- It returns an `ArtifactBundle` with corpus and query vectors and IDs, ground truth, and metadata.

### 8.4 Configuration: `factory.py`
- `load_config` reads YAML and follows `inherit: base.yaml`. `--override search.index=ivf` changes any key from the command line.
- `build_index_from_config` turns `search.index` into the right class. This is what makes the **live swap** demo possible without code changes.
- `config_for_seed` gives LSH and IVF the same seed as the embeddings they index.

### 8.5 Measuring: `benchmark.py`, `evaluation.py`
- `measure_query_latency` sends queries **one at a time** (as a real user would), after warmup, with FAISS pinned to 1 thread.
  - It reports mean, p50, p95 and p99.
  - p95 means 95 % of queries are at least this fast.
- `PeakRssSampler` samples process memory every 5 ms during the build to find its true peak.
- `benchmark_bundle` builds the index, times it, and computes ANN and semantic recall. It writes one CSV row.
- `evaluation.py`:
  - `ann_recall_at_k` and `semantic_recall_at_k`;
  - `summarize_seed_values`: mean ± std over seeds, with std undefined (NaN) for one seed.

### 8.6 Experiments: `search/experiments.py`
| Command | Question | What it does |
|---|---|---|
| `e2` | Q2 metrics | exact search with cosine, dot and Euclidean, on raw and on normalized vectors; compares top-10 lists |
| `e5` | Q5 scaling | Flat vs HNSW at 10k / 100k / 500k: build time, memory, latency, recall |
| `e6` | Q6 mixed spaces | Transformer corpus searched with GRU query vectors: recall drops to 0 and results collapse onto a few "hub" items |
| `e7` | Q7 trade-offs | sweeps LSH bits/tables, IVF `nprobe` and HNSW `efSearch` per encoder, and plots recall against latency (Pareto) |
| `live-swap` | demo | top 10 for a few queries with any index or metric chosen by `--override` |

`experiments/search_questions.py` (Member 1 side) measured the numbers in `QUESTIONS.md` with the same index classes.

---

## 9. Member 1 experiments (`experiments/`)

All of them use `common.py: Evaluator`, which loads a checkpoint, encodes, and runs an exact search.

| File | Question | Trick |
|---|---|---|
| `word_shuffle.py` | Q1: does word order matter? | Shuffle each query's words with a fixed per-query permutation (`shuffle_permutation`). BoW cannot change, by construction. |
| `length_buckets.py` | Q3: short vs long questions | Group queries by token count (`bucket_of`) and compare recall per bucket. |
| `pooling_comparison.py` | Q4: LSTM `mean` vs `last` | Same LSTM architecture with two pooling modes, also split by length. |

---

## 10. Things you may be asked in the oral exam

1. **Why freeze GloVe?** It keeps the number of trainable parameters small (the spec requires it),
   so training is fast and the variants differ only in the sentence encoder.
2. **Why packed sequences?** So padding never changes the output. This matters most for `last` pooling.
3. **Why Siamese with shared weights?** Both questions must be embedded in the same space, or distances between them mean nothing.
4. **Why does the corpus never contain the query itself?** Otherwise every query would trivially find itself as top 1.
5. **Why split by connected components?** Duplicates are transitive. A paraphrase in training would leak the answer to the test set.
6. **Why export raw vectors?** Normalization is a search decision. Raw vectors let us show that dot product on raw vectors fails (Q2).
7. **Why `IndexIDMap2`?** FAISS returns row numbers, while users need question IDs.
8. **Why does HNSW lose recall as N grows?** The graph walk is greedy. With more nodes, it more often stops at a local optimum. A larger `efSearch` explores more.
9. **Why can LSH be slower than brute force?** On "cone-shaped" embeddings most vectors share buckets, so LSH re-ranks almost everything, plus hashing overhead.
10. **What happens if the corpus and the queries come from different encoders?** Nothing crashes; the results are just garbage (Q6). `src/end_to_end.py` refuses with `IncompatibleIndexError` when the checkpoint IDs differ.
11. **Why p95 rather than the mean?** Users feel the slow queries. The 50 ms goal is about the tail.
12. **Why 3 seeds?** To separate real differences between encoders from training noise. We report mean ± std.

---

## 11. Where to start in the code (shortest path)

1. `configs/base.yaml`: every knob, with comments.
2. `src/encoders/recurrent.py` + `pooling.py`: the core model (60 + 30 lines).
3. `src/training/loss.py` + `siamese.py`: the training objective (20 + 25 lines).
4. `src/data/split.py` (docstring only): the evaluation protocol.
5. `search/base.py` (`SearchIndex`) + `search/hnsw.py`: the search contract and the default index.
6. `search/lsh.py`: the from-scratch algorithm (worth knowing well).
7. `src/end_to_end.py`: everything connected in 150 lines.

**Try it yourself:**
```powershell
.venv\Scripts\python.exe -m src.cli query --config configs/lstm.yaml --seed 42 --text "How can I improve my English?"
.venv\Scripts\python.exe -m src.cli query --config configs/bow.yaml  --seed 42 --text "How can I improve my English?"   # compare encoders
.venv\Scripts\python.exe -m search.experiments live-swap --config configs/lstm.yaml --override search.index=lsh
.venv\Scripts\python.exe -m pytest -q search/tests/test_indexes.py -v      # see what the tests guarantee
```
