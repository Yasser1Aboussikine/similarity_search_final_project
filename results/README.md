# Results

Only small summaries are committed: CSV, JSON and PNG files. The following stay local and can be
regenerated with the commands in `docs/PROJECT_REPORT.md` §12:
- per-query dumps;
- arrays (`.npy`);
- `.jsonl` logs;
- scratch files.

All numbers use the **test** query split (1,000 queries) and seeds 42/43/44 unless stated.

| Folder | Produced by | Answers |
|---|---|---|
| `member1/e1_word_shuffle/` | `python -m src.cli experiment --name word-shuffle` | Q1: word-order sensitivity |
| `member1/e3_length_buckets/` | `python -m src.cli experiment --name length-buckets` | Q3: short vs long questions |
| `member1/e4_pooling/` | `python -m src.cli experiment --name pooling-comparison` | Q4: LSTM mean vs last vs max pooling |
| `member1/questions/` | `python -m experiments.search_questions` | Q2, Q5, Q6 and Q7, the tables in `docs/QUESTIONS.md` |
| `member1/end_to_end/` | `python -m src.cli query --benchmark 1000` | 50 ms target: encode + search at 500k |
| `member1/eval/` | `python -m src.cli evaluate` | Exact test Recall@10 (LSTM seed 42) |
| `member1/significance/` | `python -m experiments.significance` | 95 % CIs per encoder and paired encoder comparisons |
| `search/e2/<variant>/` | `python -m search.experiments e2` | Member 2's runner for Q2: cosine / dot / Euclidean, raw vs normalized |
| `search/e5/` | `python -m search.experiments e5` | Member 2's runner for Q5: Flat vs HNSW at 10k / 100k / 500k |
| `search/e6/` | `python -m search.experiments e6` | Member 2's runner for Q6: Transformer index queried with GRU vectors |
| `search/e7/` | `python -m search.experiments e7` | Member 2's runner for Q7: LSH / IVF / HNSW sweeps, recall vs latency |

Member 2's runners (`search/`) and `experiments/search_questions.py` use the same index classes
and agree: E2 reproduces the Q2 table exactly, and E5/E6 match Q5/Q6 within seed noise.
Run commands and logs: `results/search_runners.log` (local).

The report figures (`docs/figures/`) are drawn from these CSVs by `python -m experiments.report_figures`.
