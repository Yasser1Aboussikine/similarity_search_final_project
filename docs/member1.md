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

## Decisions and adaptations (need team sign-off where marked)

1. **The Kaggle file reuses question IDs (team sign-off needed).** It has 789,797 distinct `qid` values but only 537,178 distinct texts, and 13,698 IDs appear with two unrelated questions (e.g. qid 902 is both "Is it possible to travel faster than light?" and "Who are all of the Quora employees?").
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
- 21 runs: 7 variants x seeds 42/43/44, every one `complete` (BoW `deterministic`).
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
| Vocabulary | 29,644 entries (29,642 GloVe words + PAD/UNK); 5,124 train token types map to UNK |
| UNK rate | train 1.80%, validation 2.07%, test 2.07% (contractions split GloVe-style; 2.55 / 2.82 / 2.85% before) |
| Truncated questions (>64 tokens) | 513 of 537,178; 0 of the test queries |

### Encoders: semantic Recall@10, exact cosine, 100k corpus, mean ± sample std over 3 seeds

| Variant | Trainable params | Validation R@10 | Test R@10 | Best epoch | Mean train time |
|---|---:|---:|---:|---|---:|
| bow | 0 | 0.7523 (deterministic) | 0.7618 | n/a | 0 s |
| rnn | 142,848 | 0.7586 ± 0.0068 | 0.7798 ± 0.0063 | 1, 1, 1 | 60 s |
| lstm | 571,392 | **0.7904 ± 0.0061** | **0.8117 ± 0.0096** | 3, 3, 4 | 111 s |
| gru | 428,544 | 0.7739 ± 0.0047 | 0.7928 ± 0.0051 | 1, 2, 2 | 75 s |
| transformer | 1,131,264 | 0.6160 ± 0.0032 | 0.6384 ± 0.0099 | 1, 1, 2 | 117 s |
| lstm_last | 571,392 | 0.6057 ± 0.0086 | 0.6296 ± 0.0032 | 1, 2, 3 | 86 s |
| lstm_max | 571,392 | 0.7863 ± 0.0104 | 0.7970 ± 0.0080 | 0, 1, 0 | 50 s |

All models also hold the frozen GloVe table (8,893,200 parameters).

Observations:
- Every neural run stopped by patience within 1–4 epochs, well inside the 40-minute cap.
- `lstm_max` is the exception: for seeds 42 and 44 its best validation score is the *untrained* network (epoch 0, before any update), and training lowered it every epoch. Its scores measure max pooling over random recurrent features, not a learned improvement.
- Training loss kept falling while validation recall peaked early. The raw-Euclidean margin loss is not aligned with cosine retrieval, which the spec flags as a known limitation of the fixed baseline.
- Hyperparameters are frozen; nothing was tuned on test data.

### Latency (LSTM seed 42, single query after warmup, exact Flat over 100k, 1 FAISS thread, 200 test queries)

| Device | Encode p50 / p95 | Search p50 / p95 | End-to-end p50 / p95 |
|---|---|---|---|
| CUDA | 2.02 / 3.62 ms | 6.00 / 8.66 ms | 8.26 / 11.57 ms |
| CPU | 1.35 / 2.11 ms | 6.60 / 9.18 ms | 7.99 / 11.06 ms |

Full system at 500k, measured with `python -m src.cli query --benchmark 1000`:
- LSTM on CPU + HNSW: **1.38 / 1.93 ms** p50/p95, Recall@10 0.705;
- LSTM on CPU + exact Flat: 34.2 / 40.5 ms, Recall@10 0.725.

(The 100k device table above was measured before contractions were split; the tokenizer change does not affect timing.)

See report §10.2b.

### E1: word-order sensitivity (test, paired over seeds)

| Variant | Original | Shuffled | Drop (pp) |
|---|---:|---:|---:|
| bow | 0.7618 | 0.7618 | 0.00 (order-invariant, as expected) |
| rnn | 0.7798 | 0.7601 | 1.98 ± 0.36 |
| lstm | 0.8117 | 0.6995 | 11.22 ± 2.32 |
| gru | 0.7928 | 0.7084 | 8.44 ± 0.85 |
| transformer | 0.6384 | 0.5754 | 6.31 ± 0.56 |

One test query has a permutation that leaves its tokens unchanged.

### E3: recall by original query length (test; bucket sizes 303 / 592 / 105 / 0)

| Variant | 1–8 | 9–16 | 17–32 | 33+ |
|---|---:|---:|---:|---|
| rnn | 0.831 | 0.770 | 0.686 | NA |
| lstm | **0.843** | **0.807** | 0.746 | NA |
| gru | 0.837 | 0.775 | **0.767** | NA |
| transformer | 0.684 | 0.635 | 0.530 | NA |
| bow | 0.826 | 0.738 | 0.710 | NA |

- No test query is longer than 32 tokens, so the 33+ bucket is empty and is reported as NA.
- The 17–32 bucket has only 105 queries, so differences there are noisy. GRU's std there is ±0.029, the LSTM's ±0.051.

### E4: LSTM mean vs last-state vs max pooling (test, paired differences mean − last)

| Bucket | Mean pooling | Last state | Max pooling | Mean − last (pp) |
|---|---:|---:|---:|---:|
| 1–8 | 0.843 | 0.722 | 0.815 | 12.2 ± 1.8 |
| 9–16 | 0.807 | 0.624 | 0.789 | 18.3 ± 0.8 |
| long (≥17) | 0.746 | 0.393 | 0.791 | 35.4 ± 10.0 |
| all | 0.812 | 0.630 | 0.797 | 18.2 ± 0.6 |

Mean pooling beats the last state in every bucket and every seed, and the gap grows with length. Max pooling is close to mean overall (−1.5 pp, not significant) but is mostly an untrained network (see above).

Outputs:
- `results/member1/e1_word_shuffle/`, `e3_length_buckets/` and `e4_pooling/`: `seed_level.csv`, `summary.csv` and PNG plots.
- `results/member1/per_query/`: per-query rows.
- `checkpoints/<variant>/seed_<s>/`: run logs.
