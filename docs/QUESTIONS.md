# Answers to the Project Questions, from Measurements

Every number here was measured on the real QQP data (`source: qqp`), with the final tokenizer, which splits contractions GloVe-style. For the full system description, see [`PROJECT_REPORT.md`](PROJECT_REPORT.md).

**Common setup (unless a question says otherwise):**

| Setting | Value |
|---|---|
| Queries | The 1,000 held-out **test** queries; never used for training or model selection |
| Corpus | The 100k-question corpus (`artifacts/subsets/corpus_100000.npy`) |
| Metric | Semantic Recall@10 over direct duplicate labels |
| Aggregation | Mean ± sample std over training seeds 42 / 43 / 44, paired by seed when comparing |
| Encoders | `bow`, `rnn`, `lstm`, `gru`, `transformer` (mean pooling), `lstm_last` (last hidden state) and, in Q4, `lstm_max` (max pooling) |
| Search | Member 2's indexes, unchanged: Flat, HNSW (M 32, efC 200, efS 64), IVF (nlist 512, nprobe 16), LSH (12 bits × 16 tables) |
| Latency | Single query, one FAISS thread, after warm-up |
| Raw results | `results/member1/` (E1/E3/E4) and `results/member1/questions/` (Q2/Q5/Q6/Q7) |

Reference exact-cosine test Recall@10:

| bow | rnn | lstm | gru | transformer | lstm_last | lstm_max |
|---:|---:|---:|---:|---:|---:|---:|
| 0.762 | 0.780 ± 0.006 | **0.812 ± 0.010** | 0.793 ± 0.005 | 0.638 ± 0.010 | 0.630 ± 0.003 | 0.797 ± 0.008 |

---

## Q1. Shuffle the word order inside each test query. How much does Recall@10 drop for each encoder?

**Method (E1, `experiments/word_shuffle.py`).**
- Each test query's tokens are permuted with a fixed per-query permutation, seeded from
  `SeedSequence([42, qid_low32, qid_high32])`, so every encoder sees exactly the same shuffled text.
- Only queries are shuffled; the corpus stays in its original order.
- The drop is computed per seed, then averaged.
- One of the 1,000 test queries is unchanged by its permutation.

| Encoder | Original R@10 | Shuffled R@10 | Drop (points) | Relative drop |
|---|---:|---:|---:|---:|
| bow | 0.762 | 0.762 | **0.00** | 0 % |
| rnn | 0.780 | 0.760 | 1.98 ± 0.36 | 2.5 % |
| transformer | 0.638 | 0.575 | 6.31 ± 0.56 | 9.9 % |
| gru | 0.793 | 0.708 | 8.44 ± 0.85 | 10.6 % |
| lstm | 0.812 | 0.699 | **11.22 ± 2.32** | 13.8 % |

**Answer.**
- **BoW does not change at all.** It averages word vectors, so it cannot see order. This exact zero also serves as a correctness check of the experiment.
- **Every sequence model drops.** The two best encoders drop the most: LSTM by 11.2 points and GRU by 8.4.
- **After shuffling, LSTM (0.699) and GRU (0.708) fall *below* the order-blind BoW baseline (0.762).**
  The 3–5 points they gained over BoW come from word order (and more): with order destroyed,
  their learned order-dependent features actively hurt.
- **The simple RNN is the least order-sensitive sequence model** (2.0 points). This is consistent with it
  behaving close to a smoothed average of its inputs; it is also the model that gains least over BoW.
- **The Transformer**, despite positional encodings, loses 6.3 points, less than the gated RNNs. Its
  representations carry less order information, in line with its weak absolute performance (see Q3 and Q7).

Plot: `results/member1/e1_word_shuffle/e1_word_shuffle.png`.

---

## Q2. Rank with cosine, dot product and Euclidean on unit-length vectors, then on raw vectors. When are the top-10 lists identical?

**Method** (`experiments/search_questions.py q2`).
- For each encoder × seed, exact Flat search runs with each of the three metrics, once on
  L2-normalized ("unit") vectors and once on the raw exported vectors.
- Each top-10 list is compared with the reference ranking: exact cosine on unit vectors.
- Three agreement measures are recorded:
  - the fraction of queries whose **ordered top-10 list is identical**;
  - the fraction whose top-10 *set* is identical;
  - the average overlap.

**Theory.**
- For unit vectors, `‖q − x‖² = 2 − 2·cos(q, x)` and `q·x = cos(q, x)`. All three metrics are monotone transforms of each other, so the rankings must agree.
- For raw vectors only cosine is scale-invariant:
  - dot product adds a reward for large `‖x‖`;
  - Euclidean adds a penalty for `‖x‖` far from `‖q‖`.

**Share of test queries whose top-10 list is identical to unit-cosine** (mean of 3 seeds):

| Encoder | unit cosine | unit dot | unit Euclidean | raw cosine | raw dot | raw Euclidean | corpus norm CV* |
|---|---:|---:|---:|---:|---:|---:|---:|
| bow | 1.000 | 1.000 | 0.993 | 1.000 | 0.000 | 0.018 | 0.100 |
| rnn | 1.000 | 1.000 | 0.998 | 1.000 | 0.000 | 0.010 | 0.047 |
| lstm | 1.000 | 1.000 | 0.997 | 1.000 | 0.000 | 0.015 | 0.407 |
| gru | 1.000 | 1.000 | 0.998 | 1.000 | 0.000 | 0.033 | 0.155 |
| transformer | 1.000 | 1.000 | 0.978 | 1.000 | 0.000 | **0.782** | **0.001** |
| lstm_last | 1.000 | 1.000 | 0.999 | 1.000 | 0.000 | 0.031 | 0.173 |

\* Coefficient of variation (std / mean) of the corpus vector norms. A smaller value means the norms are more nearly equal.

**Recall@10 of each ranking:**

| Encoder | unit (all three metrics) | raw cosine | raw dot | raw Euclidean |
|---|---:|---:|---:|---:|
| bow | 0.762 | 0.762 | 0.028 | 0.765 |
| rnn | 0.780 | 0.780 | 0.000 | 0.774 |
| lstm | 0.812 | 0.812 | 0.062 | 0.768 |
| gru | 0.793 | 0.793 | 0.119 | 0.775 |
| transformer | 0.638 | 0.638 | 0.122 | 0.638 |
| lstm_last | 0.630 | 0.630 | 0.016 | 0.619 |

**Answer: when the top-10 lists are identical.**

1. **On unit-length vectors, all three metrics give the same ranking.**
   - Cosine and dot are identical on 100 % of queries.
   - Euclidean is identical on 97.8–99.9 % of queries, and on the remaining ones the average overlap is at least 99.9 %.
   - Recall@10 is exactly the same.
   - The rare differences are float32 rounding, not a real disagreement. FAISS computes `‖q−x‖²` and `q·x`
     with different arithmetic, so two neighbours whose cosines differ by about 10⁻⁷ can swap places.
   - That is why the Transformer has the most swaps (97.8 %): its vectors sit in a very narrow cone (random pairs have
     cosine about 0.996), so near-ties are frequent.
2. **On raw vectors, cosine is still identical,** because it normalizes internally.
3. **Raw dot product never gives the same list** (0 % identical) and destroys retrieval (Recall@10 of 0.00–0.12).
   - It ranks by `‖x‖·cos`, so a few long vectors win for every query.
   - For the LSTM, the 10,000 result slots contain only 2,291–3,048 distinct questions (by seed), with a mean norm of 1.65–1.77 against a corpus mean of about 0.85.
   - For BoW, only 625 distinct questions appear.
   - These *hubs* are returned regardless of the query.
4. **Raw Euclidean approaches cosine exactly as far as the norms are equal.**
   - Transformer norms are nearly constant (CV 0.001), and 78 % of its lists are identical (95 % as sets).
   - For the other encoders (CV 0.05–0.41) only 1–3 % of lists are identical, although about 72–85 % of the items still overlap.
   - The recall cost tracks the norm spread: LSTM, with the most spread-out norms, loses 4.3 points (0.812 → 0.768); the Transformer loses nothing.

**Rule.** The three rankings are identical if and only if every vector has the same length, which
normalization guarantees. On raw vectors, only cosine is safe. Our system therefore uses cosine, or
equivalently dot or L2 on normalized vectors, which is what makes HNSW/IVF inner-product indexes valid.

---

## Q3. Bucket queries by length. Where do the RNN, LSTM, GRU and Transformer curves separate?

**Method (E3, `experiments/length_buckets.py`).**
- Test queries are bucketed by their original token count: 1–8 (303 queries), 9–16 (592), 17–32 (105), 33+ (0).
- No test query is longer than 32 tokens. (Splitting contractions makes some questions one token longer, so the buckets differ slightly from earlier drafts.)
- Gaps are paired per seed.

**Recall@10 by bucket:**

| Encoder | 1–8 | 9–16 | 17–32 | Drop short → long |
|---|---:|---:|---:|---:|
| lstm | **0.843** | **0.807** | 0.746 | −9.7 |
| gru | 0.837 | 0.775 | **0.767** | −7.0 |
| rnn | 0.831 | 0.770 | 0.686 | −14.5 |
| transformer | 0.684 | 0.635 | 0.530 | −15.4 |
| bow (reference) | 0.826 | 0.738 | 0.710 | −11.6 |

**Paired gaps in points** (mean ± std over seeds, with [min, max] across the 3 seeds):

| Comparison | 1–8 | 9–16 | 17–32 |
|---|---:|---:|---:|
| LSTM − RNN | +1.2 ± 1.8 [−0.7, 2.8] | **+3.7 ± 0.5 [3.1, 4.1]** | +6.1 ± 6.8 [0.8, 13.7] |
| GRU − RNN | +0.6 ± 2.3 [−2.0, 2.4] | +0.4 ± 0.9 [−0.5, 1.3] | **+8.2 ± 4.2 [4.9, 12.9]** |
| GRU − LSTM | −0.6 ± 1.2 [−1.5, 0.8] | **−3.2 ± 0.9 [−4.3, −2.6]** | +2.1 ± 2.5 [−0.8, 4.1] |
| LSTM − Transformer | +16.0 ± 0.6 | +17.3 ± 0.8 | +21.7 ± 6.9 |
| RNN − BoW | +0.5 ± 0.6 | +3.2 ± 0.5 | −2.5 ± 2.8 [−4.3, 0.8] |

**Answer.**
- **The Transformer is separated from the start.** It sits 16–22 points below the LSTM in
  *every* bucket, including the shortest questions. Its gap is not length-related; it is a general
  weakness of this under-trained model (see the report, §10.1).
- **On short questions (1–8 tokens), RNN, LSTM and GRU overlap.** Their differences there (0.6–1.2 points) are smaller than the seed-to-seed noise, and the sign flips between seeds.
- **At 9–16 tokens the LSTM separates.** It leads the GRU by 2.6–4.3 points and the RNN by 3.1–4.1 points in *every* seed (0.807 against 0.775 and 0.770).
- **On long questions (17–32 tokens) the gated models pull away from the RNN.**
  - GRU holds up best (0.767, losing only 7.0 points from short to long), then LSTM (0.746).
  - The plain RNN degrades most (0.686). GRU beats it by 4.9–12.9 points in every seed.
  - The RNN falls below the BoW average on long questions in 2 of 3 seeds (−2.5 points on average). Its
    advantage over BoW exists only for short and medium inputs, the vanishing-gradient signature of
    ungated recurrence.
- **Caveat.** The long bucket has only 105 queries and its seed std is large (±2.5–7 points), so the
  GRU-vs-LSTM order on long questions is not settled: the sign flips between seeds.

Plot: `results/member1/e3_length_buckets/e3_length_buckets.png`.

---

## Q4. For the LSTM, does the last hidden state or mean pooling work better on long questions?

**Method (E4, `experiments/pooling_comparison.py`).**
- The same LSTM architecture, training data, hyperparameters and seeds, trained three times: with mean pooling
  over all real-token hidden states (`lstm`), with the hidden state at the last real token (`lstm_last`), and with
  an element-wise max over the real-token hidden states (`lstm_max`).
- Packed sequences ensure "last" is the true last token, not padding; padding is masked out of the mean and the max.

| Query length | Mean pooling | Last hidden state | Max pooling | Mean − last (paired, points) |
|---|---:|---:|---:|---:|
| 1–8 (303) | 0.843 | 0.722 | 0.815 | +12.2 ± 1.8 |
| 9–16 (592) | 0.807 | 0.624 | 0.789 | +18.3 ± 0.8 |
| **≥ 17 (105)** | **0.746** | **0.393** | 0.791 | **+35.4 ± 10.0** |
| All (1,000) | 0.812 | 0.630 | 0.797 | +18.2 ± 0.6 |

**Answer: mean pooling is clearly better than the last state, and most of all on long questions.**
- On questions of 17 or more tokens, mean pooling retrieves 74.6 % of duplicates and last-state only 39.3 %, a gap of 35 points.
- Mean pooling wins in every bucket and every seed, and the gap roughly triples from short to long questions.
- Last-state recall nearly halves from short to long (0.722 → 0.393); mean pooling loses only 10 points.

**Why.**
- The last hidden state must compress the whole question into one state after processing every token, and
  it is biased toward the final words. In questions these are often generic: "…in India?", "…?".
- Information from the beginning ("How do I learn…") has to survive many recurrent steps.
- Mean pooling gives every position a direct path to the sentence vector, and gives the gradient a direct path back to every position. It is also
  more robust to the 1–4 epochs of training the models received.

**Max pooling: good scores, but not from training.**
- Overall it is 1.5 points below mean pooling (paired bootstrap p = 0.08, not significant), and on long questions it is ahead (0.791 vs 0.746, but ±7.7 points across seeds).
- For seeds 42 and 44 its best validation score came at **epoch 0, before any training**: the randomly initialised LSTM, max-pooled over frozen GloVe, already scored 0.780 and 0.798. Training then lowered it every epoch (seed 42: 0.780 → 0.774 → 0.753). Seed 43 improved only slightly in epoch 1 (0.777 → 0.780). The same happened before the tokenizer fix.
- So the max-pooling numbers mostly measure *random* recurrent features: a max over 256 random nonlinear projections of the word vectors behaves like a rich, order-light bag of words. With this contrastive loss, training does not improve it. We report it, but do not count it as a learned pooling win.

Plot: `results/member1/e4_pooling/e4_pooling.png`.

---

## Q5. Grow the corpus from 10k to 500k. What does each 10× more data cost brute force and HNSW? {#q5}

**Method** (`experiments/search_questions.py q5`).
- Uses the LSTM (the best encoder), **seeds 42, 43 and 44**, and the nested corpora 10k → 100k → 500k. Each larger corpus contains the smaller ones.
- Brute force is Member 2's exact `FlatIndex` (FAISS `IndexFlatIP` on unit vectors).
- HNSW uses the default M = 32, efConstruction = 200, efSearch = 64. Each seed's graph is built with that seed.
- Latency is single-query (p50 / p95 over 200 test queries) with **one FAISS thread**. Build time uses all CPU threads.
- Values are mean ± std over the 3 seeds (ddof = 1).

| Corpus | Index | Build | Index memory | Search p50 | Search p95 | ANN Recall@10 vs exact | Semantic Recall@10 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10k | Flat | 0.06 ± 0.01 s | 9.8 MB | 0.52 ± 0.04 ms | 0.67 ± 0.08 ms | 1.000 | 0.893 ± 0.011 |
| 10k | HNSW | 0.34 ± 0.03 s | 12.4 MB | 0.17 ± 0.01 ms | 0.23 ± 0.03 ms | 0.995 ± 0.004 | 0.884 ± 0.015 |
| 100k | Flat | 0.36 ± 0.00 s | 98 MB | 5.7 ± 0.1 ms | 6.5 ± 0.5 ms | 1.000 | 0.812 ± 0.010 |
| 100k | HNSW | 16.4 ± 1.1 s | 124 MB | 0.24 ± 0.01 ms | 0.64 ± 0.10 ms | 0.989 ± 0.002 | 0.797 ± 0.010 |
| 500k | Flat | 2.1 ± 0.2 s | 492 MB | **28.3 ± 0.1 ms** | 30.2 ± 0.8 ms | 1.000 | 0.720 ± 0.006 |
| 500k | HNSW | 143 ± 7 s | 622 MB | **0.35 ± 0.02 ms** | 0.90 ± 0.27 ms | 0.979 ± 0.002 | 0.699 ± 0.010 |

**Cost of each 10× more data.** The factor is fitted per seed on a log–log scale across 10k / 100k / 500k
and averaged over the seeds. The measured 10k → 100k step, which is exactly 10×, is shown in brackets.

| | Brute force (Flat) | HNSW |
|---|---|---|
| Search latency, p50 | **× 10.6 ± 0.5** (× 11.1), linear: every query scans every vector | **× 1.6 ± 0.1** (× 1.4), close to logarithmic |
| Build time | × 8 (just copying vectors) | **× 36 ± 1** (× 48); graph construction is super-linear |
| Memory | × 10, at 1,032 bytes per vector (256 × 4 B) | × 10, at 1,304 bytes per vector (+272 B of graph links) |
| Accuracy vs exact | none lost (always exact) | ANN recall 0.995 → 0.989 → 0.979 (about −0.7 points per step) |

**Answer.**
- **Brute force pays at query time.**
  - Latency grows linearly with the data: about 10× per 10× corpus, from 0.52 ms at 10k to 28 ms p50 at 500k.
  - At 500k, brute force still meets the 50 ms target on one core, but with little margin.
    - Measured end to end with LSTM encoding on CPU (report §10.2b), it takes 34.2 ms p50 and 40.5 ms p95. HNSW takes 1.38 / 1.93 ms.
    - Extrapolating linearly, brute force would miss the target at around 600k questions.
  - Its build cost is trivial.
- **HNSW pays at build time and in memory instead.**
  - Building is about 36× slower per 10× data: 143 s at 500k versus 2 s for Flat.
  - It uses about 26 % more memory than the raw vectors.
  - Query latency barely moves: 0.24 ms p50 at 100k and 0.35 ms at 500k. That is **about 80× faster than brute force at 500k**.
  - It loses a little accuracy as the graph grows: it misses about 2 % of the exact top-10 at 500k. In semantic Recall@10 the gap to exact search is 1.0 ± 0.5 points at 10k, 1.5 ± 0.2 at 100k and 2.2 ± 0.4 at 500k. Raising `efSearch` buys this back (see Q7).
- **Both indexes lose semantic recall as the corpus grows** (0.893 → 0.812 → 0.720 even for exact search).
  - This is not an index effect. Every query's true duplicates are present in all three corpora (they come first in the nested order).
  - The larger corpus adds 490k plausible distractors that compete for the 10 slots.
  - So the drop is a property of the *encoder's* discrimination, and is what a real deployment would see.

---

## Q6. Query a Transformer-built index with GRU vectors of the same size. What happens, and why?

**Method** (`experiments/search_questions.py q6`).
- The index is built from the Transformer's 100k corpus embeddings (256-d), both as HNSW and as Flat.
- It is then queried with the test queries encoded by the **Transformer** (matched) and by the **GRU** (incompatible, also 256-d).
- The same seeds are used for both encoders.
- Member 2's loader refuses this combination by default: its provenance guard compares checkpoint
  fingerprints. We loaded the two bundles separately to run the experiment deliberately.

| Index | Queries | Recall@10 | Mean top-1 cosine | Distinct items in all result slots | Lists containing the single most-returned item |
|---|---|---:|---:|---:|---:|
| HNSW | Transformer (matched) | **0.631 ± 0.009** | 0.9998 | 89 % | 0.5 % |
| HNSW | GRU (incompatible) | **0.000 ± 0.000** | 0.098 | 9 % | 48 % |
| Flat | Transformer (matched) | **0.638 ± 0.010** | 0.9998 | 89 % | 0.5 % |
| Flat | GRU (incompatible) | **0.000 ± 0.000** | 0.100 | 7 % | 57 % |

**What happens.**
- Nothing crashes: the dimensions match (256 = 256), so FAISS returns well-formed results with no error.
- The results are worthless. Recall@10 is **exactly 0.000** for all 3 seeds, on both the exact and the approximate index.
  Not one of 3,000 query lists contained a true duplicate.
- The outputs show the typical *hub* pattern: a handful of corpus items are returned for almost every query.
  - One item appears in 41–63 % of all 1,000 result lists, depending on seed and index.
  - Only 5–10 % of the 10,000 result slots are distinct items.
  - Top-1 similarity falls from about 1.0 to about 0.1.

**Why.** Diagnostics are in `q6_diagnostics.csv`.
- **The coordinates mean different things.** Each encoder learned its own 256 axes from its own random
  initialization. There is no reason for axis *i* of the GRU to correspond to axis *i* of the
  Transformer, and the networks are not even of the same type. Measured on the same test question, the
  cosine between its Transformer vector and its GRU vector is only **0.01–0.15**, about the level of
  unrelated vectors.
- **They are not a rotation of each other either.**
  - Matching only the dimension is not enough: even each model's own notion of "neighbour" differs.
  - For a given query, the Transformer's top-10 and the GRU's top-10 (each searched in its own space) share only **24 %** of items.
  - So no simple alignment would turn one space into the other.
- **Geometry makes it worse.**
  - Transformer corpus vectors occupy a very narrow cone (random pairs have cosine 0.996–0.998).
  - A GRU query vector points somewhere else entirely, so the "nearest" items are just the few corpus
    vectors at the edge of that cone closest to the GRU direction, the same ones for every query. That produces the hubs.
- **Takeaway.** A vector index is bound to the exact encoder (and checkpoint) that built it. The
  dimension is the only thing FAISS checks, so compatibility must be enforced by metadata. That is why
  exports carry a `checkpoint_id` and the loader refuses mismatched spaces unless explicitly overridden.
  Swapping the encoder means re-encoding and re-indexing the whole corpus.

---

## Q7. Once the index is approximate, does the best encoder still win?

**Method** (`experiments/search_questions.py q7`).
- All 6 encoders × 3 seeds, 100k corpus, test queries.
- Each encoder's vectors go into each of Member 2's indexes, with the speed/accuracy knob swept:
  - HNSW (M = 32, efConstruction = 200), with `efSearch` ∈ {8, 16, 64, 256};
  - IVF (nlist = 512), with `nprobe` ∈ {1, 4, 16, 64};
  - LSH (random hyperplanes, exact re-ranking of candidates), with 12 or 16 bits × 16 tables.
- Two things are measured:
  - **semantic Recall@10**, i.e. does the system still find true duplicates;
  - **ANN Recall@10**, the share of that encoder's *own* exact top-10 that the index recovers.
- Latency is p50 for a single query on one thread, on an otherwise idle machine.
- Member 2's independent E7 runner swept a wider grid with the earlier tokenizer and matched our recall exactly on every shared setting (`results/search/e7/`).

**Semantic Recall@10** (mean of 3 seeds; the best value in each row is in bold):

| Index | Setting | bow | rnn | lstm | gru | transformer | lstm_last | Winner per seed (42/43/44) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Flat | exact | 0.762 | 0.780 | **0.812** | 0.793 | 0.638 | 0.630 | lstm ×3 |
| HNSW | efSearch 8 | 0.584 | 0.627 | **0.728** | 0.606 | 0.593 | 0.576 | lstm ×3 |
| HNSW | efSearch 16 | 0.617 | 0.659 | **0.756** | 0.653 | 0.605 | 0.596 | lstm ×3 |
| HNSW | efSearch 64 (default) | 0.698 | 0.725 | **0.797** | 0.733 | 0.631 | 0.621 | lstm ×3 |
| HNSW | efSearch 256 | 0.735 | 0.763 | **0.808** | 0.769 | 0.636 | 0.629 | lstm ×3 |
| IVF | nprobe 1 | 0.367 | 0.407 | **0.494** | 0.478 | 0.428 | 0.371 | lstm, gru, lstm |
| IVF | nprobe 4 | 0.559 | 0.609 | **0.672** | 0.664 | 0.572 | 0.535 | lstm ×3 |
| IVF | nprobe 16 (default) | 0.679 | 0.732 | **0.768** | 0.749 | 0.627 | 0.610 | lstm ×3 |
| IVF | nprobe 64 | 0.740 | 0.771 | **0.803** | 0.783 | 0.637 | 0.629 | lstm ×3 |
| LSH | 12 bits × 16 tables | 0.757 | 0.780 | 0.742 | **0.787** | 0.638 | 0.626 | gru, gru, rnn |
| LSH | 16 bits × 16 tables | 0.738 | **0.780** | 0.649 | 0.759 | 0.638 | 0.617 | rnn ×3 |

**Paired LSTM − GRU gap in points** (mean, [min, max] over seeds):

| Setting | LSTM − GRU |
|---|---|
| Flat | +1.9 [+1.5, +2.4] |
| HNSW efSearch 8 / 16 / 64 / 256 | **+12.2** / +10.3 / +6.4 / +3.9, positive in every seed |
| IVF nprobe 1 / 4 / 16 / 64 | +1.6 / +0.8 / +1.9 / +2.0; positive in every seed except nprobe 1 (seed 43) |
| LSH 12-bit / 16-bit | −4.5 / −10.9, negative in every seed |

**What each index costs** (p50 latency in ms, and for LSH the average number of candidates re-ranked out of 100,000):

| Setting | bow | rnn | lstm | gru | transformer | lstm_last |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 6.9 | 5.7 | 5.7 | 5.6 | 5.7 | 6.0 |
| HNSW efSearch 64 | 0.28 | 0.25 | 0.23 | 0.21 | 0.23 | 0.23 |
| IVF nprobe 16 | 0.60 | 0.56 | 0.53 | 0.61 | 0.60 | 0.54 |
| LSH 12-bit: ms | 44 | 71 | **3.0** | 32 | 75 | 37 |
| LSH 12-bit: candidates | 62,548 | 99,964 | **5,072** | 43,778 | 99,999 | 50,931 |
| LSH 16-bit: ms | 26 | 68 | **0.65** | 13 | 72 | 22 |
| LSH 16-bit: candidates | 36,005 | 99,557 | **1,206** | 20,577 | 99,995 | 29,724 |

**ANN Recall@10** (how much of its own exact top-10 each encoder keeps), HNSW efSearch 16 / 64:

| bow | rnn | lstm | gru | transformer | lstm_last |
|---:|---:|---:|---:|---:|---:|
| 0.877 / 0.964 | 0.877 / 0.968 | **0.943 / 0.989** | 0.858 / 0.951 | 0.945 / 0.990 | 0.937 / 0.991 |

**Answer: yes, with the graph and cluster indexes the best encoder keeps winning.** The comparison has to be made at equal *cost*, not equal settings.

1. **HNSW: the LSTM wins at every setting, and its lead grows as the index gets more approximate.**
   - The lead over GRU is about 2 points under exact search, but 4 → 6 → 10 → 12 points as `efSearch` drops from 256 to 8, positive in every seed.
   - Part of the reason is how much of its own top-10 each encoder keeps: at efSearch 16 the LSTM keeps 94.3 %, while GRU, RNN and BoW keep only 86–88 %. A cheap HNSW therefore hurts those encoders much more.
   - This is not simply about how spread out the vectors are. The Transformer, whose vectors are the most bunched up (random pairs: cosine 0.996, against 0.25 for the LSTM), keeps just as much (94.5 %), and so does LSTM-last. What carries the LSTM is a larger exact lead *and* a small ANN loss.
   - At efSearch 64 (0.23 ms), LSTM + HNSW (0.797) beats every other encoder even when *they* use exact search, including GRU-exact (0.793), which is 24× slower.
2. **IVF: the ranking stays the same.**
   - The LSTM leads the GRU by about 2 points at nprobe 16 and 64 in every seed, and both stay clearly above RNN, BoW, Transformer and LSTM-last.
   - With very few probes (nprobe 1, under 0.2 ms) every encoder collapses to recall 0.37–0.49. The cluster probing, not the encoder, is then the bottleneck.
   - The bottom of the ranking never changes under HNSW or IVF: Transformer and LSTM-last are last everywhere.
3. **LSH: the ranking flips, but only because LSH does not approximate the same amount for every encoder.**
   - Random-hyperplane LSH puts vectors that lie in a narrow cone into the *same* buckets.
   - For the clustered encoders the "candidates" are most of the corpus: RNN 99,964 and Transformer 99,999 of 100,000. LSH then degenerates into slow brute force (68–75 ms, about 12× *slower* than Flat), which is why its recall equals the exact recall.
   - For the well-spread LSTM, LSH actually prunes: 5,072 or 1,206 candidates, at 3.0 or 0.65 ms. So the LSTM is the *only* encoder paying LSH's real accuracy price (ANN recall 0.72 / 0.50).
   - At similar latency the LSTM still wins. LSTM + LSH-16 (0.65 ms) gets 0.649, but LSTM + HNSW at efSearch 256 (also 0.65 ms) gets 0.808, far above anything the other encoders reach at that speed.

**Conclusion.**
- With a properly tuned approximate index (HNSW at efSearch 64, 0.23 ms, or IVF at nprobe 16–64), the best encoder still wins. With HNSW it wins by *more* than under exact search.
- Rankings measured with a fixed LSH configuration are misleading: LSH's effective cost varies by 100× between encoders. Encoders must be compared at matched latency or matched candidate count.
- Production choice for this project: **LSTM + HNSW (efSearch 64)**. It gives Recall@10 0.797 at about 0.23 ms per query on 100k (0.699 at 0.35 ms on 500k, see Q5; 0.705 end to end for seed 42).

Raw results: `results/member1/questions/q7_seed_level.csv` and `q7_summary.csv`.
