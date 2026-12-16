# Which encoder, which distance, which index? A semantic search engine over 500k Quora questions

*Big Data Analytics FA26, Project 1. Code, configs and the command behind every number:
repository `README.md`. Full technical detail: `docs/PROJECT_REPORT.md`.*

## 1. System and protocol

The engine answers a typed question with its 10 nearest neighbours among up to 500k Quora questions. The
pipeline has four swappable parts, each changed by one line of config:
- **encoder**: BoW, RNN, LSTM, GRU or Transformer;
- **sentence vector**: mean, last-state or max pooling;
- **distance**: cosine, dot or Euclidean;
- **index**: brute force, our NumPy random-hyperplane LSH, FAISS IVF or HNSW.

**Data.**
- QQP: 537,178 distinct questions after cleaning, of which 148,776 are labelled duplicate edges.
- 13,698 reused Kaggle IDs were re-keyed by text.
- **Leakage control is the key design choice.** Duplicates are transitive: if A≡B and B≡C, training on both pairs reveals A≈C. So we built connected components over the duplicate edges (union-find) and assigned *whole components* to train / validation / test (80/10/10). No chain of labels crosses splits.

**Queries and corpus.**
- 1,000 validation and 1,000 test queries were drawn from the held-out components. Each query's direct duplicates (3,660 in total) are its relevant set, and they are kept in the corpus.
- A question is never both a query and an answer.
- The 10k ⊂ 100k ⊂ 500k corpora are prefixes of one list that starts with all relevant items. Growing the corpus therefore only adds distractors.

**Training (fixed for all variants).**
- Frozen GloVe-300 with a train-only vocabulary; d = 256.
- Siamese network (shared weights) with a margin contrastive loss on 87,339 training pairs: AdamW, early stopping on validation Recall@10.
- Every run took under 3 minutes of its 40-minute budget.

**Reporting.**
- Test Recall@10, mean ± std over seeds 42/43/44.
- Latency is per single query after warm-up, with FAISS on one CPU thread.
- 15 automated invariant checks and 90+ unit tests guard the protocol.

## 2. Results

**Table 1.** Test Recall@10 on the 100k corpus. *CI*: 95 % bootstrap interval over queries. *Latency*: search
p50 at 100k. Encoding a query with the LSTM takes about 1.3 ms more on CPU.

| Encoder | Exact Recall@10 | 95 % CI | Exact search | HNSW (efS 64) Recall@10 | HNSW search | Shuffle drop | Params |
|---|---:|---|---:|---:|---:|---:|---:|
| **LSTM (mean)** | **0.801 ± 0.010** | 0.781–0.820 | 6.5 ms | **0.788 ± 0.009** | 0.30 ms | 9.6 pts | 571k |
| GRU | 0.789 ± 0.016 | 0.768–0.810 | 6.8 ms | 0.737 ± 0.022 | 0.31 ms | 7.5 pts | 429k |
| RNN | 0.776 ± 0.009 | 0.755–0.797 | 7.1 ms | 0.718 ± 0.012 | 0.40 ms | 2.5 pts | 143k |
| BoW (GloVe mean) | 0.759 | 0.736–0.783 | 7.5 ms | 0.702 | 0.41 ms | 0.0 pts | 0 |
| Transformer | 0.633 ± 0.010 | 0.609–0.656 | 6.9 ms | 0.627 ± 0.013 | 0.38 ms | 4.7 pts | 1.13M |
| LSTM (last state) | 0.604 ± 0.012 | 0.578–0.629 | 11.5 ms | 0.599 ± 0.011 | 0.35 ms | — | 571k |
| LSTM (max) | 0.797 ± 0.007 | 0.778–0.815 | 6.3 ms | 0.744 ± 0.020 | 0.26 ms | — | 571k |

**Headline (the "done when" criterion).** At **500k** questions, LSTM + HNSW answers a typed question **end to end
(encode + search) in 1.85 ms p50 / 2.73 ms p95**, with Recall@10 = 0.702. Exact brute force at 500k takes
38.0 / 44.7 ms (Recall@10 0.730). Both meet the 50 ms target, but brute force has only about 5 ms of headroom.

![Recall vs latency](figures/fig1_recall_latency.png)

**Figure 1.** Recall@10 vs single-query search latency (100k corpus, test split, mean over 3 seeds). One curve
per encoder × index. Each curve follows its own knob:
- HNSW: efSearch 8 → 256 (FAISS raises 8 to at least k = 10);
- IVF: nprobe 1 → 64;
- LSH: 12 then 16 bits, with 16 tables.

The black square is exact brute force.

![Experiments](figures/fig2_experiments.png)

**Figure 2.** (a) Recall@10 lost when each test query's words are shuffled. (b) Recall by query length.
(c) LSTM pooling. (d) Search latency from 10k to 500k (LSTM, 3 seeds). Error bars: std over seeds.

## 3. What decides quality: the encoder

**Gating and averaging matter more than size.**
- The gated recurrent encoders lead. **LSTM and GRU are statistically tied** (paired bootstrap difference +1.2 pts, CI −0.3 to +2.6). The LSTM beats the RNN (+2.4, p = 0.009) and BoW (+4.1, p < 0.001).
- The parameter-free GloVe average is a strong baseline. A plain RNN does not beat it significantly (+1.7, CI includes 0).
- The Transformer has the most parameters and is 17 points behind. Its vectors collapse into a narrow cone (random pairs have cosine 0.995, against 0.22 for the LSTM). With 87k pairs and 1–2 useful epochs, self-attention trained from scratch is data-starved; the recurrent inductive bias generalises better at this scale.
- All models reached peak validation recall within 1–4 epochs while training loss kept falling. The loss works on raw Euclidean distance while retrieval ranks by cosine, so checkpoints are selected on validation Recall@10, the retrieval metric itself.

**Word order (Fig. 2a).**
- BoW is unchanged by shuffling, by construction. That exact zero doubles as a correctness check.
- The better the encoder, the more it relies on order: LSTM −9.6, GRU −7.5, Transformer −4.7, RNN −2.5 pts.
- Shuffled, the LSTM (0.705) and GRU (0.715) fall *below* order-blind BoW. Their advantage over BoW is built from order-dependent features, which actively hurt when order is destroyed.

**Length (Fig. 2b).**
- The Transformer is separated at every length, so its weakness is general, not length-related.
- RNN, LSTM and GRU overlap within seed noise up to 16 tokens, and **separate only beyond 16 tokens**: GRU 0.760, LSTM 0.705, RNN 0.664.
- On long questions the plain RNN even drops below BoW, in every seed. That is the classic vanishing-gradient signature of ungated recurrence: early words fade before the end of the sequence. Gates keep them.
- The RNN's drop on long questions is consistent across all three seeds.

**Pooling (Fig. 2c).**
- Mean pooling beats the last hidden state in every bucket and every seed. The gap grows from +15 pts (1–8 tokens) to **+33 pts on questions of 17+ tokens** (0.705 vs 0.375).
- The last state must carry the whole question through every recurrent step and is biased towards the final, often generic words ("…in India?").
- Mean pooling gives every token a direct path to the sentence vector, and gives the gradient a direct path back to every token.
- **Max pooling** is statistically tied with mean pooling overall (0.797 vs 0.801; −0.4 pts, p = 0.63) and is the strongest variant on questions of 17+ tokens (0.787 vs 0.705): the per-dimension maximum keeps the strongest feature however long the question is.
- Its selected checkpoint is the initialised network for seeds 42 and 44 (epoch 1 for seed 43). Max-pooled recurrent features over GloVe already reach 0.77–0.80 validation recall before training, and the contrastive objective does not raise them further.

## 4. What decides correctness: the distance

On unit vectors, ‖q − x‖² = 2 − 2·cos and q·x = cos, so all three distances rank identically.
- Cosine and dot gave identical top-10 lists on 100 % of queries; Euclidean on 97.9–100 %. The rest are float32 near-ties, and recall is identical.
- On raw vectors, only cosine is safe.
  - **Raw dot product never reproduces the list** (0 % identical) and destroys retrieval (Recall@10 0.00–0.11). It ranks by ‖x‖·cos, so a few long-norm *hub* vectors win every query: for the LSTM, only 2,837 distinct questions fill 10,000 result slots.
  - Raw Euclidean matches cosine exactly as far as the norms are equal. The Transformer's norms are almost constant (CV 0.003), and 77 % of its lists are identical. The LSTM's norms vary most (CV 0.40), and it loses 4.7 pts.
- **Rule:** normalise, then any of the three is correct. That is also what makes inner-product ANN indexes valid.

**The distance is only defined within one embedding space (Q6).**
- We queried a Transformer-built index with GRU vectors of the same size (256). Nothing failed, because FAISS only checks the dimension, yet **Recall@10 was exactly 0.000** on all seeds, for both Flat and HNSW.
- Results collapsed onto hubs: one item appeared in up to 56 % of all lists, and only about 10 % of result slots were distinct.
- Each encoder learned its own axes from its own initialisation. The same question's Transformer and GRU vectors have cosine 0.02–0.15, and their own-space neighbourhoods overlap by only 23 %, so no rotation maps one space onto the other.
- An index is bound to the exact checkpoint that built it. Our exports therefore carry a `checkpoint_id`, and the search side refuses mismatched spaces.

## 5. What decides speed: the index

**Scaling (Fig. 2d, LSTM, 3 seeds).**
- *Brute force* pays at query time: O(N·d) per query. Latency grows about 10× per 10× data, from 0.7 ms at 10k to 31.7 ± 2.5 ms p50 at 500k. Build time is trivial (3 s), and memory is 1,032 B per vector.
- *HNSW* pays at build time and in memory instead. Its greedy descent through a navigable small-world graph visits roughly O(log N) nodes, so latency grows only about 1.7× per 10× data (0.46 ms at 500k, about 70× faster than brute force). But graph construction is super-linear (163 s at 500k, about 35× per 10×), and the links add 26 % memory (1,304 B per vector).
- Semantic recall falls from 0.886 to 0.717 between 10k and 500k *even for exact search*. Every relevant item is present at every size, so this is the encoder's discrimination facing 490k more distractors, not an index effect. HNSW adds only a 0.7–2.1 pt gap on top (ANN recall 0.997 → 0.982).

**Does the best encoder still win once the index is approximate? (Fig. 1)** Yes, provided encoders are compared at equal *cost*.
- **HNSW: the LSTM's lead grows as search gets cheaper.** It is about 1 pt over GRU under exact search, then 3 → 5 → 10 → 11 pts as efSearch drops from 256 to 8.
  - At efSearch 64 the LSTM keeps 99.1 % of its exact top-10, against 95–97 % for GRU, RNN and BoW.
  - Cheaper graph search therefore costs the LSTM the least recall among the strong encoders.
  - LSTM + HNSW at 0.3 ms (0.788) beats every other encoder's *exact* score except GRU's (0.789, 20× slower).
- **IVF** keeps the top of the ranking (LSTM ≈ GRU) at every nprobe. With a single probe (under 0.2 ms) every encoder collapses to 0.34–0.48: k-means cell boundaries cut through neighbourhoods, and probing, not the encoder, becomes the bottleneck.
- **LSH appears to flip the ranking, but it doesn't approximate equally.**
  - A random hyperplane separates two vectors with probability θ/π. A table requires all 12 (or 16) bits to match (AND), and 16 tables are OR-ed. That makes a steep collision curve *in angle*.
  - Encoders whose vectors lie in a narrow cone (RNN, Transformer) put almost the whole corpus into the query's buckets: 99,976 and 99,998 of 100,000 candidates. LSH then degenerates into brute force that is 10–20× slower than Flat, which is why its recall equals the exact recall.
  - Only for the well-spread LSTM does LSH prune (1,260–4,836 candidates), so only the LSTM pays LSH's accuracy price.
  - Fixed LSH settings therefore give each encoder a different budget; Fig. 1 compares them at matched latency instead.

**Chosen configuration:** LSTM, mean pooling, cosine on normalised vectors, HNSW (M 32, efSearch 64).
- At 100k: 0.788 Recall@10 at 0.30 ms.
- At 500k: 0.702 at 1.85 ms end to end.
- For a higher recall ceiling, raise efSearch (0.798 at efSearch 256, about 1 ms). The remaining gap to perfect recall is the encoder's, not the index's.

## 6. Conclusion

- **The encoder sets the quality ceiling.** Gated recurrence with mean pooling (LSTM, 0.801) gives the best representation, ahead of a larger Transformer trained from scratch; word order and gating, not parameter count, drive the gains.
- **The distance must match the geometry.** On normalised vectors cosine, dot and Euclidean are interchangeable; on raw vectors only cosine is safe, and vectors from different checkpoints must never share an index.
- **The index sets the cost.** HNSW reaches near-exact recall at sub-millisecond latency and grows roughly logarithmically with the corpus, while brute force grows linearly.
- **Deployed configuration:** LSTM, mean pooling, cosine on normalised vectors, HNSW (M 32, efSearch 64). It answers a typed question over 500k questions in 1.85 ms p50 end to end, 27× under the 50 ms target.
