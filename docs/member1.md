# Member 1: Representation Learning (implementation notes, commands, status)

This implements the Member 1 specification in `docs/SPEC_MEMBER1.md`: data preparation, tokenizer,
GloVe vocabulary, five sentence encoders, Siamese training, exact semantic evaluation,
embedding export for Member 2, and experiments E1/E3/E4. The Member 2 `search/` package
never imports from `src/`.

## Environment

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe -m pytest -q          # Member 1 + Member 2 tests, CPU only
```

Tested on: Python 3.11, torch 2.14.1+cu126, faiss-cpu 1.16.1, numpy 2.4.6, Windows 11,
NVIDIA GTX 1660 Ti (6 GB). Exact versions are in `requirements.txt` and in every run's
`run_meta.json`.

Inputs (git-ignored, under `data/raw/`):

| File | Source | SHA-256 |
|---|---|---|
| `questions.csv` | Kaggle `quora/question-pairs-dataset` (labeled, with `qid1`/`qid2`) | `6c821a0b…0f26` |
| `glove.6B.300d.txt` | `glove.6B.zip`, fetched from the Stanford NLP Hugging Face mirror (`huggingface.co/stanfordnlp/glove`) because `nlp.stanford.edu` was unreachable | file `a12599d4…3c40`, zip `6471382c…c837` |

## Commands

```powershell
$py = ".venv\Scripts\python.exe"
& $py -m src.cli prepare-data  --config configs/base.yaml    # clean, split, queries, ground truth, subsets
& $py -m src.cli prepare-vocab --config configs/base.yaml    # train-only vocab, GloVe table, token cache
& $py -m src.cli smoke --device cpu                          # synthetic end-to-end run (source: synthetic)

& $py -m src.cli train    --config configs/lstm.yaml --seed 42 --device cuda
& $py -m src.cli evaluate --config configs/lstm.yaml --seed 42 --split validation --device cuda
& $py -m src.cli evaluate --config configs/lstm.yaml --seed 42 --split test --latency 200 --device cuda
& $py -m src.cli export   --config configs/lstm.yaml --seed 42 --corpus-size 100000 --device cuda
& $py -m src.cli validate-export --path artifacts/embeddings/lstm/seed_42

# Everything, sequentially: 7 variants (incl. lstm_last, lstm_max) x seeds 42/43/44, 100k exports, then E1/E3/E4.
& $py -m src.cli run-all --device cuda --seeds 42 43 44 --export-size 100000

& $py -m src.cli experiment --name word-shuffle       --seeds 42 43 44 --device cuda
& $py -m src.cli experiment --name length-buckets     --seeds 42 43 44 --device cuda
& $py -m src.cli experiment --name pooling-comparison --seeds 42 43 44 --device cuda
& $py -m src.cli info --config configs/transformer.yaml   # parameter counts

# End-to-end search with Member 2's index (typed text, or N timed test queries)
& $py -m src.cli query --config configs/lstm.yaml --seed 42 --text "How do I learn Python?"
& $py -m src.cli query --config configs/lstm.yaml --seed 42 --corpus-size 500000 --benchmark 1000

# Side-by-side demo (top 5 of two encoders) and significance tests
& $py -m src.cli compare --configs configs/lstm.yaml configs/bow.yaml --qid 758
& $py -m experiments.significance
```

`run-all` checks the data, GPU and disk first. It keeps finished checkpoints (use `--replace`
to retrain), resumes interrupted runs from `latest.pt`, and logs failures to
`results/member1/run_all_log.json` without stopping the batch.

Inference adapter for live queries or end-to-end latency (CPU works for any checkpoint):

```python
from src.encoders import load_encoder
enc = load_encoder("checkpoints/transformer/seed_42", device="cpu")
vecs = enc.encode(["How do I learn Python?"])   # (1, 256) raw float32, unnormalized
```

## Configuration

- `configs/base.yaml` holds the shared base (Member 1 keys plus Member 2's `search` and `evaluation`).
- Each variant file is one line on top of it, for example `configs/gru.yaml` is `inherit: base.yaml` plus `encoder: {type: gru}`.
- `configs/lstm_last.yaml` is `encoder: {type: lstm, pooling: last}`.
- Precedence is: base < variant < `--override key.path=value` / `--seed`.
- The resolved YAML is saved in every run directory.
- `encoder.output_dim` is inferred: 300 for BoW, 256 for the neural encoders. Setting it to a contradictory value raises an error.
- Artifact names follow the spec: plain family for mean pooling, otherwise `<family>_<pooling>`.

## Decisions and adaptations

1. **The Kaggle file reuses question IDs.** It has 789,797 distinct `qid` values but only 537,178 distinct texts, and 13,698 IDs appear with two unrelated questions (e.g. qid 902 is both "Is it possible to travel faster than light?" and "Who are all of the Quora employees?").
   - Under the spec's default (fail), the data cannot be prepared at all.
   - `data.id_conflict_policy: text_identity` resolves this deterministically:
     - each pair side is identified by its own text;
     - an ID's primary text is the one at its first occurrence;
     - each text keeps the smallest original ID whose primary text it is, or gets a fresh ID above the original range (11,559 texts);
     - the 18,901 re-bound occurrences are audited in `data/processed/qid_conflicts.csv`.
   - Result: 537,178 canonical questions, matching the known QQP size.
2. **Pair-aware corpus fill.** The ordered corpus sequence is: targets, then train questions in the order of a seeded shuffle of train *pairs*, then the remaining train questions, then the held-out non-query questions. All subsets are prefixes of this sequence.
   - This is the spec's suggested policy ("prefer enough train-group questions in the 100k development subset to produce a useful number of labeled pairs").
   - It keeps 87,339 training pairs inside the 100k subset. Filling with random train questions would have kept roughly 16k.
3. **Vocabulary.** Tokens come from questions in `train_pairs.csv` only. Train tokens with no GloVe entry share the single `<UNK>` row and get no row of their own.
4. **Experiments package location.** It lives at `experiments/` (as in the spec layout) rather than under `src/`. It is imported as `experiments.*`.
5. **Validation schedule.** Validation runs after every epoch, plus an epoch-0 validation of the untrained model. Epoch 0 is a reference point and a measurement of validation cost, used to reserve budget, and it counts against the budget. If training never beats it, the untrained weights are what gets selected.
6. **Budget.** 40 minutes of wall-clock per seed per variant, counting training, validation and checkpointing. Exports are timed separately.
7. **Member 2 integration notes.**
   - `queries.csv` uses the split values `validation` and `test`.
   - Member 2's loader now resolves directories from `encoder.type` + `encoder.pooling` (`lstm_last`), and accepts these variant configs directly (`inherit:` support).

## Status (measured 2026-12-15, `run-all`, GTX 1660 Ti)

Done:
- Data preparation; all 15 split checks pass (`data/processed/split_manifest.json`).
- Vocabulary and GloVe table.
- 18 runs: 6 variants x seeds 42/43/44, every one `complete` (BoW `deterministic`).
- 100k exports for all 18 runs; all pass `validate-export`.
- E1, E3 and E4 on the test split.

Also done:
- 500k exports for LSTM seeds 42, 43 and 44 (Q5 scaling and end-to-end latency).
- 4-page report: `docs/REPORT.md` / `docs/REPORT.pdf`. Full write-up: `docs/PROJECT_REPORT.md`. Measured answers to the project questions: `docs/QUESTIONS.md`.

Open:
- Instructor confirmation of the budget interpretation and of the ID-reuse policy.

### Data

| | Value |
|---|---|
| Canonical questions | 537,178 |
| Labeled edges | 403,776 (148,776 positive) |
| Train / validation / test questions | 429,743 / 53,718 / 53,717 (80.0 / 10.0 / 10.0%) |
| Queries | 1,000 validation + 1,000 test, 3,660 relevance targets |
| Positives per query | mean 1.88, max 32 (39 queries have more than 10, so recall cannot reach 1 for them) |
| Train pairs in the 100k dev subset | 87,339 (51,440 positive / 35,899 negative) |
| Vocabulary | 29,474 entries (29,472 GloVe words + PAD/UNK); 6,345 train token types map to UNK |
| UNK rate | train 2.55%, validation 2.82%, test 2.85% |
| Truncated questions (>64 tokens) | 457 of 537,178; 0 of the test queries |

### Encoders: semantic Recall@10, exact cosine, 100k corpus, mean ± sample std over 3 seeds

| Variant | Trainable params | Validation R@10 | Test R@10 | Best epoch | Mean train time |
|---|---:|---:|---:|---|---:|
| bow | 0 | 0.7534 (deterministic) | 0.7594 | n/a | 0 s |
| rnn | 142,848 | 0.7551 ± 0.0108 | 0.7764 ± 0.0092 | 1, 2, 1 | 63 s |
| lstm | 571,392 | **0.7886 ± 0.0030** | **0.8007 ± 0.0098** | 4, 3, 2 | 100 s |
| gru | 428,544 | 0.7792 ± 0.0021 | 0.7892 ± 0.0156 | 1, 3, 1 | 76 s |
| transformer | 1,131,264 | 0.6066 ± 0.0159 | 0.6326 ± 0.0103 | 2, 1, 1 | 125 s |
| lstm_last | 571,392 | 0.5890 ± 0.0114 | 0.6040 ± 0.0117 | 1, 2, 1 | 75 s |
| lstm_max | 571,392 | 0.7858 ± 0.0093 | 0.7967 ± 0.0075 | 0, 1, 0 | 53 s |

All models also hold the frozen GloVe table (8,842,200 parameters).

Observations:
- Every neural run stopped by patience within 1–4 epochs, well inside the 40-minute cap.
- Training loss kept falling while validation recall peaked early; the loss uses raw Euclidean distance while retrieval ranks by cosine, so checkpoints are selected on validation Recall@10.
- Hyperparameters are frozen; nothing was tuned on test data.

### Latency (LSTM seed 42, single query after warmup, exact Flat over 100k, 1 FAISS thread, 200 test queries)

| Device | Encode p50 / p95 | Search p50 / p95 | End-to-end p50 / p95 |
|---|---|---|---|
| CUDA | 2.02 / 3.62 ms | 6.00 / 8.66 ms | 8.26 / 11.57 ms |
| CPU | 1.35 / 2.11 ms | 6.60 / 9.18 ms | 7.99 / 11.06 ms |

Full system at 500k, measured with `python -m src.cli query --benchmark 1000`:
- LSTM on CPU + HNSW: **1.85 / 2.73 ms** p50/p95, Recall@10 0.702;
- LSTM on CPU + exact Flat: 38.0 / 44.7 ms, Recall@10 0.730.

See report §10.2b.

### E1: word-order sensitivity (test, paired over seeds)

| Variant | Original | Shuffled | Drop (pp) |
|---|---:|---:|---:|
| bow | 0.7594 | 0.7594 | 0.00 (order-invariant, as expected) |
| rnn | 0.7764 | 0.7514 | 2.50 ± 0.66 |
| lstm | 0.8007 | 0.7051 | 9.56 ± 1.98 |
| gru | 0.7892 | 0.7146 | 7.46 ± 1.99 |
| transformer | 0.6326 | 0.5853 | 4.73 ± 1.74 |

One test query has a permutation that leaves its tokens unchanged.

### E3: recall by original query length (test; bucket sizes 314 / 583 / 103 / 0)

| Variant | 1–8 | 9–16 | 17–32 | 33+ |
|---|---:|---:|---:|---|
| rnn | 0.832 | 0.766 | 0.664 | NA |
| lstm | 0.849 | 0.792 | 0.705 | NA |
| gru | 0.837 | 0.769 | **0.760** | NA |
| transformer | 0.669 | 0.630 | 0.538 | NA |
| bow | 0.814 | 0.740 | 0.701 | NA |

- No test query is longer than 31 tokens, so the 33+ bucket is empty and is reported as NA.
- The 17–32 bucket holds 103 queries; GRU's std there is ±0.034.

### E4: LSTM mean vs last-state vs max pooling (test, paired differences mean − last)

| Bucket | Mean pooling | Last state | Max pooling | Mean − last (pp) |
|---|---:|---:|---:|---:|
| 1–8 | 0.849 | 0.696 | 0.816 | 15.3 ± 2.2 |
| 9–16 | 0.792 | 0.595 | 0.788 | 19.7 ± 1.3 |
| long (≥17) | 0.705 | 0.375 | 0.787 | 33.0 ± 5.1 |
| all | 0.801 | 0.604 | 0.797 | 19.7 ± 0.6 |

Mean pooling beats the last state in every bucket, and the gap grows with length. Max pooling ties with mean overall and leads on long questions; its selected checkpoints are epochs 0, 1, 0, i.e. mostly the initialised network.

Outputs:
- `results/member1/e1_word_shuffle/`, `e3_length_buckets/` and `e4_pooling/`: `seed_level.csv`, `summary.csv` and PNG plots.
- `results/member1/per_query/`: per-query rows.
- `checkpoints/<variant>/seed_<s>/`: run logs.
