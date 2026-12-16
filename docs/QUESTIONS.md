# Answers to the Project Questions, from Measurements

Every number here was measured on the real QQP data (`source: qqp`). For the full system description, see [`PROJECT_REPORT.md`](PROJECT_REPORT.md).

**Common setup (unless a question says otherwise):**

| Setting | Value |
|---|---|
| Queries | The 1,000 held-out **test** queries; never used for training or model selection |
| Corpus | The 100k-question corpus (`artifacts/subsets/corpus_100000.npy`) |
| Metric | Semantic Recall@10 over direct duplicate labels |
| Aggregation | Mean ± sample std over training seeds 42 / 43 / 44, paired by seed when comparing |
| Encoders | `bow`, `rnn`, `lstm`, `gru`, `transformer` (mean pooling) and `lstm_last` (last hidden state) |
| Search | Member 2's indexes, unchanged: Flat, HNSW (M 32, efC 200, efS 64), IVF (nlist 512, nprobe 16), LSH (12 bits × 16 tables) |
| Latency | Single query, one FAISS thread, after warm-up |
| Raw results | `results/member1/` (E1/E3/E4) and `results/member1/questions/` (Q2/Q5/Q6/Q7) |

Reference exact-cosine test Recall@10:

| bow | rnn | lstm | gru | transformer | lstm_last |
|---:|---:|---:|---:|---:|---:|
| 0.759 | 0.776 ± 0.009 | **0.801 ± 0.010** | 0.789 ± 0.016 | 0.633 ± 0.010 | 0.604 ± 0.012 |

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
| bow | 0.759 | 0.759 | **0.00** | 0 % |
| rnn | 0.776 | 0.751 | 2.50 ± 0.66 | 3.2 % |
| transformer | 0.633 | 0.585 | 4.73 ± 1.74 | 7.4 % |
| gru | 0.789 | 0.715 | 7.46 ± 1.99 | 9.5 % |
| lstm | 0.801 | 0.705 | **9.56 ± 1.98** | 11.9 % |

**Answer.**
- **BoW does not change at all.** It averages word vectors, so it cannot see order. This exact zero also serves as a correctness check of the experiment.
- **Every sequence model drops.** The two best encoders drop the most: LSTM by 9.6 points and GRU by 7.5.
- **After shuffling, LSTM (0.705) and GRU (0.715) fall *below* the order-blind BoW baseline (0.759).**
  The roughly 4 points they gained over BoW come from word order (and more): with order destroyed,
  their learned order-dependent features actively hurt.
- **The simple RNN is the least order-sensitive sequence model** (2.5 points). This is consistent with it
  behaving close to a smoothed average of its inputs; it is also the model that gains least over BoW.
- **The Transformer**, despite positional encodings, loses only 4.7 points. Its representations carry
  little order information overall, in line with its weak absolute performance (see Q3 and Q7).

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
| bow | 1.000 | 1.000 | 0.993 | 1.000 | 0.000 | 0.014 | 0.103 |
| rnn | 1.000 | 1.000 | 0.996 | 1.000 | 0.000 | 0.014 | 0.040 |
| lstm | 1.000 | 1.000 | 0.998 | 1.000 | 0.000 | 0.010 | 0.401 |
| gru | 1.000 | 1.000 | 0.999 | 1.000 | 0.000 | 0.027 | 0.174 |
| transformer | 1.000 | 1.000 | 0.979 | 1.000 | 0.000 | **0.767** | **0.003** |
| lstm_last | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 0.029 | 0.163 |

\* Coefficient of variation (std / mean) of the corpus vector norms. A smaller value means the norms are more nearly equal.

**Recall@10 of each ranking:**

| Encoder | unit (all three metrics) | raw cosine | raw dot | raw Euclidean |
|---|---:|---:|---:|---:|
| bow | 0.759 | 0.759 | 0.034 | 0.764 |
| rnn | 0.776 | 0.776 | 0.000 | 0.776 |
| lstm | 0.801 | 0.801 | 0.057 | 0.754 |
| gru | 0.789 | 0.789 | 0.108 | 0.771 |
| transformer | 0.633 | 0.633 | 0.082 | 0.633 |
| lstm_last | 0.604 | 0.604 | 0.015 | 0.597 |

**Answer: when the top-10 lists are identical.**

1. **On unit-length vectors, all three metrics give the same ranking.**
   - Cosine and dot are identical on 100 % of queries.
   - Euclidean is identical on 97.9–100 % of queries, and on the remaining ones the average overlap is at least 99.9 %.
   - Recall@10 is exactly the same.
   - The rare differences are float32 rounding, not a real disagreement. FAISS computes `‖q−x‖²` and `q·x`
     with different arithmetic, so two neighbours whose cosines differ by about 10⁻⁷ can swap places.
   - That is why the Transformer has the most swaps (97.9 %): its vectors sit in a very narrow cone (random pairs have
     cosine about 0.995), so near-ties are frequent.
2. **On raw vectors, cosine is still identical,** because it normalizes internally.
3. **Raw dot product never gives the same list** (0 % identical) and destroys retrieval (Recall@10 of 0.00–0.11).
   - It ranks by `‖x‖·cos`, so a few long vectors win for every query.
   - For the LSTM, the 10,000 result slots contain only 2,837 distinct questions, with a mean norm of 2.03 against a corpus mean of 0.86.
   - For BoW, only 701 distinct questions appear.
   - These *hubs* are returned regardless of the query.
4. **Raw Euclidean approaches cosine exactly as far as the norms are equal.**
   - Transformer norms are nearly constant (CV 0.003), and 77 % of its lists are identical (95 % as sets).
   - For the other encoders (CV 0.04–0.40) only 1–3 % of lists are identical, although about 70–84 % of the items still overlap.
   - The recall cost tracks the norm spread: LSTM, with the most spread-out norms, loses 4.7 points (0.801 → 0.754); RNN and Transformer lose nothing.

**Rule.** The three rankings are identical if and only if every vector has the same length, which
normalization guarantees. On raw vectors, only cosine is safe. Our system therefore uses cosine, or
equivalently dot or L2 on normalized vectors, which is what makes HNSW/IVF inner-product indexes valid.

---

## Q3. Bucket queries by length. Where do the RNN, LSTM, GRU and Transformer curves separate?

**Method (E3, `experiments/length_buckets.py`).**
- Test queries are bucketed by their original token count: 1–8 (314 queries), 9–16 (583), 17–32 (103), 33+ (0).
- No test query is longer than 31 tokens.
- Gaps are paired per seed.

**Recall@10 by bucket:**

| Encoder | 1–8 | 9–16 | 17–32 | Drop short → long |
|---|---:|---:|---:|---:|
| lstm | **0.849** | **0.792** | 0.705 | −14.4 |
| gru | 0.837 | 0.769 | **0.760** | −7.7 |
| rnn | 0.832 | 0.766 | 0.664 | −16.8 |
| transformer | 0.669 | 0.630 | 0.538 | −13.1 |
| bow (reference) | 0.814 | 0.740 | 0.701 | −11.3 |

**Paired gaps in points** (mean ± std over seeds, with [min, max] across the 3 seeds):

| Comparison | 1–8 | 9–16 | 17–32 |
|---|---:|---:|---:|
| LSTM − RNN | +1.7 ± 2.2 [0.1, 4.2] | +2.5 ± 2.3 [0.1, 4.7] | +4.1 ± 1.3 [3.2, 5.7] |
| GRU − RNN | +0.5 ± 1.3 [−0.8, 1.8] | +0.2 ± 1.3 [−0.7, 1.7] | **+9.6 ± 4.4 [5.9, 14.4]** |
| GRU − LSTM | −1.2 ± 2.4 [−3.7, 1.1] | −2.3 ± 3.5 [−5.1, 1.7] | **+5.5 ± 4.7 [2.7, 10.8]** |
| LSTM − Transformer | +18.0 ± 1.9 | +16.2 ± 1.2 | +16.7 ± 5.7 |
| RNN − BoW | +1.7 ± 1.0 | +2.6 ± 1.2 | **−3.7 ± 1.0** [−4.7, −2.8] |

**Answer.**
- **The Transformer is separated from the start.** It sits 16–18 points below the recurrent models in
  *every* bucket, including the shortest questions. Its gap is not length-related; it is a general
  weakness of this under-trained model (see the report, §10.1).
- **RNN, LSTM and GRU overlap on short and medium questions (1–16 tokens).**
  - Their differences there (0.2–2.5 points) are about the size of the seed-to-seed noise, and the sign flips between seeds.
  - The LSTM is slightly ahead on average.
- **They separate in the long bucket (17–32 tokens).**
  - GRU holds up best (0.760, losing only 7.7 points from short to long).
  - LSTM is next (0.705).
  - The plain RNN degrades most (0.664).
  - GRU beats RNN by 5.9–14.4 points and LSTM by 2.7–10.8 points in *every* seed.
  - On long questions the plain RNN even falls below the BoW average, by 3.7 points in every seed. Its
    advantage over BoW exists only for short inputs, the classic vanishing-gradient signature of
    ungated recurrence.
- The long bucket holds 103 queries (seed std ±4–5 points). The RNN's long-question collapse is
  consistent across all seeds.

Plot: `results/member1/e3_length_buckets/e3_length_buckets.png`.

---

## Q4. For the LSTM, does the last hidden state or mean pooling work better on long questions?

**Method (E4, `experiments/pooling_comparison.py`).**
- The same LSTM architecture, training data, hyperparameters and seeds, trained twice: once with mean pooling
  over all real-token hidden states (`lstm`) and once with the hidden state at the last real token (`lstm_last`).
- Packed sequences ensure "last" is the true last token, not padding.

| Query length | Mean pooling | Last hidden state | Max pooling | Mean − last (paired, points) |
|---|---:|---:|---:|---:|
| 1–8 (314) | 0.849 | 0.696 | 0.816 | +15.3 ± 2.2 |
| 9–16 (583) | 0.792 | 0.595 | 0.788 | +19.7 ± 1.3 |
| **≥ 17 (103)** | **0.705** | **0.375** | **0.787** | **+33.0 ± 5.1** |
| All (1,000) | 0.801 | 0.604 | 0.797 | +19.7 ± 0.6 |

**Answer: mean pooling is clearly better, and most of all on long questions.**
- On questions of 17 or more tokens, mean pooling retrieves 70.5 % of duplicates and last-state only 37.5 %, a gap of 33 points.
- Mean pooling wins in every bucket and every seed, and the gap roughly doubles from short to long questions.
- Last-state recall nearly halves from short to long (0.696 → 0.375); mean pooling loses only 14 points.
- **Max pooling** (`lstm_max`, the per-dimension maximum over real tokens) ties with mean pooling overall (0.797 vs 0.801; paired difference −0.4 points, p = 0.63) and holds up best on long questions (0.787 at 17+ tokens): the strongest feature survives however many tokens follow it. Its selected checkpoint is the initialised network for seeds 42 and 44 (epoch 1 for seed 43), so this representation comes from max-pooling random recurrent features of GloVe rather than from contrastive training.

**Why.**
- The last hidden state must compress the whole question into one state after processing every token, and
  it is biased toward the final words. In questions these are often generic: "…in India?", "…?".
- Information from the beginning ("How do I learn…") has to survive many recurrent steps.
- Mean pooling gives every position a direct path to the sentence vector, and gives the gradient a direct path back to every position. It is also
  more robust to the 1–4 epochs of training the models received.

Plot: `results/member1/e4_pooling/e4_pooling.png`.

---

## Q5. Grow the corpus from 10k to 500k. What does each 10× more data cost brute force and HNSW? {#q5}

**Method** (`experiments/search_questions.py q5`).
- Uses the LSTM (the best encoder), **seeds 42, 43 and 44**, and the nested corpora 10k → 100k → 500k. Each larger corpus contains the smaller ones.
- Brute force is Member 2's exact `FlatIndex` (FAISS `IndexFlatIP` on unit vectors).
- HNSW uses the default M = 32, efConstruction = 200, efSearch = 64. Each seed's graph is built with that seed.
- Latency is single-query (p50 / p95 over 200 test queries) with **one FAISS thread**. Build time uses all CPU threads.
- Values are mean ± std over the 3 seeds (ddof = 1).
- p50 is stable across seeds. p95 at 500k depends on background load on the machine, so read it as indicative only.

| Corpus | Index | Build | Index memory | Search p50 | Search p95 | ANN Recall@10 vs exact | Semantic Recall@10 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10k | Flat | 0.09 ± 0.03 s | 9.8 MB | 0.67 ± 0.08 ms | 1.16 ± 0.31 ms | 1.000 | 0.886 ± 0.005 |
| 10k | HNSW | 0.42 ± 0.05 s | 12.4 MB | 0.19 ± 0.04 ms | 0.28 ± 0.06 ms | 0.997 | 0.880 ± 0.008 |
| 100k | Flat | 0.41 ± 0.01 s | 98 MB | 7.0 ± 1.3 ms | 9.6 ± 1.6 ms | 1.000 | 0.801 ± 0.010 |
| 100k | HNSW | 21.9 ± 3.3 s | 124 MB | 0.52 ± 0.20 ms | 1.06 ± 0.48 ms | 0.991 ± 0.002 | 0.788 ± 0.009 |
| 500k | Flat | 3.0 ± 1.6 s | 492 MB | **31.7 ± 2.5 ms** | 60 ± 24 ms | 1.000 | 0.717 ± 0.015 |
| 500k | HNSW | 163 ± 16 s | 622 MB | **0.46 ± 0.10 ms** | 1.08 ± 0.20 ms | 0.982 ± 0.002 | 0.696 ± 0.016 |

**Cost of each 10× more data.** The factor is fitted per seed on a log–log scale across 10k / 100k / 500k
and averaged over the seeds. The measured 10k → 100k step, which is exactly 10×, is shown in brackets.

| | Brute force (Flat) | HNSW |
|---|---|---|
| Search latency, p50 | **× 9.8 ± 1.2** (× 10.6), linear: every query scans every vector | **× 1.7 ± 0.4** (× 2.7), close to logarithmic |
| Build time | × 8 (just copying vectors) | **× 35 ± 5** (× 53); graph construction is super-linear |
| Memory | × 10, at 1,032 bytes per vector (256 × 4 B) | × 10, at 1,304 bytes per vector (+272 B of graph links) |
| Accuracy vs exact | none lost (always exact) | ANN recall 0.997 → 0.991 → 0.982 (about −0.7 points per step) |

**Answer.**
- **Brute force pays at query time.**
  - Latency grows linearly with the data: about 10× per 10× corpus, from 0.7 ms at 10k to 32 ms p50 at 500k.
  - At 500k, brute force sits near the edge of the 50 ms target on one core.
    - Measured end to end with LSTM encoding on CPU (report §10.2b), it takes 38.0 ms p50 and 44.7 ms p95. HNSW takes 1.85 / 2.73 ms.
    - The tail is already unreliable: search p95 reached 36–83 ms across the three runs.
    - Brute force would miss the target at around 600k+.
  - Its build cost is trivial.
- **HNSW pays at build time and in memory instead.**
  - Building is about 35× slower per 10× data: 163 s at 500k versus 3 s for Flat.
  - It uses about 26 % more memory than the raw vectors.
  - Query latency barely moves: about 0.5 ms p50 and 1 ms p95 at both 100k and 500k. That is **about 70× faster than brute force at 500k**.
  - It loses a little accuracy as the graph grows: it misses about 2 % of the exact top-10 at 500k. In semantic Recall@10 the gap to exact search is 0.7 ± 0.3 points at 10k, 1.3 ± 0.2 at 100k and 2.1 ± 0.6 at 500k. Raising `efSearch` buys this back (see Q7).
- **Both indexes lose semantic recall as the corpus grows** (0.886 → 0.801 → 0.717 even for exact search).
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
| HNSW | Transformer (matched) | **0.627 ± 0.013** | 0.9998 | 89 % | 0.5 % |
| HNSW | GRU (incompatible) | **0.000 ± 0.000** | 0.093 | 11 % | 37 % |
| Flat | Transformer (matched) | **0.633 ± 0.010** | 0.9998 | 89 % | 0.5 % |
| Flat | GRU (incompatible) | **0.000 ± 0.000** | 0.095 | 9 % | 56 % |

**What happens.**
- Nothing crashes: the dimensions match (256 = 256), so FAISS returns well-formed results with no error.
- The results are worthless. Recall@10 is **exactly 0.000** for all 3 seeds, on both the exact and the approximate index.
  Not one of 3,000 query lists contained a true duplicate.
- The outputs show the typical *hub* pattern: a handful of corpus items are returned for almost every query.
  - One item appears in 37 % (HNSW) to 56 % (Flat) of all 1,000 result lists.
  - Only 9–11 % of the 10,000 result slots are distinct items.
  - Top-1 similarity falls from about 1.0 to about 0.09.

**Why.** Diagnostics are in `q6_diagnostics.csv`.
- **The coordinates mean different things.** Each encoder learned its own 256 axes from its own random
  initialization. There is no reason for axis *i* of the GRU to correspond to axis *i* of the
  Transformer, and the networks are not even of the same type. Measured on the same test question, the
  cosine between its Transformer vector and its GRU vector is only **0.02–0.15**, about the level of
  unrelated vectors.
- **They are not a rotation of each other either.**
  - Matching only the dimension is not enough: even each model's own notion of "neighbour" differs.
  - For a given query, the Transformer's top-10 and the GRU's top-10 (each searched in its own space) share only **23 %** of items.
  - So no simple alignment would turn one space into the other.
- **Geometry makes it worse.**
  - Transformer corpus vectors occupy a very narrow cone (random pairs have cosine 0.995).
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
- Latency is p50 for a single query on one thread.
- All search runs used the same code and the same machine, with nothing else running.

**Semantic Recall@10** (mean of 3 seeds; the best value in each row is in bold):

| Index | Setting | bow | rnn | lstm | gru | transformer | lstm_last | Winner per seed (42/43/44) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Flat | exact | 0.759 | 0.776 | **0.801** | 0.789 | 0.633 | 0.604 | lstm, lstm, gru |
| HNSW | efSearch 8 | 0.581 | 0.615 | **0.731** | 0.621 | 0.586 | 0.554 | lstm ×3 |
| HNSW | efSearch 16 | 0.619 | 0.657 | **0.757** | 0.661 | 0.603 | 0.572 | lstm ×3 |
| HNSW | efSearch 64 (default) | 0.702 | 0.718 | **0.788** | 0.737 | 0.627 | 0.599 | lstm ×3 |
| HNSW | efSearch 256 | 0.733 | 0.752 | **0.798** | 0.768 | 0.632 | 0.603 | lstm ×3 |
| IVF | nprobe 1 | 0.382 | 0.414 | 0.480 | **0.484** | 0.417 | 0.340 | lstm, gru, gru |
| IVF | nprobe 4 | 0.567 | 0.617 | **0.660** | 0.657 | 0.559 | 0.511 | lstm, lstm, gru |
| IVF | nprobe 16 (default) | 0.681 | 0.723 | **0.750** | 0.744 | 0.619 | 0.581 | lstm, lstm, gru |
| IVF | nprobe 64 | 0.738 | 0.766 | **0.793** | 0.783 | 0.632 | 0.602 | lstm, lstm, gru |
| LSH | 12 bits × 16 tables | 0.755 | 0.776 | 0.736 | **0.780** | 0.633 | 0.603 | gru, rnn, gru |
| LSH | 16 bits × 16 tables | 0.739 | **0.776** | 0.644 | 0.749 | 0.633 | 0.595 | rnn ×3 |

**Paired LSTM − GRU gap in points** (mean, [min, max] over seeds):

| Setting | LSTM − GRU |
|---|---|
| Flat | +1.1 [−1.0, 3.8] |
| HNSW efSearch 8 / 16 / 64 / 256 | **+10.9** / +9.6 / +5.1 / +3.0, positive in every seed |
| IVF nprobe 1 / 4 / 16 / 64 | −0.5 / +0.3 / +0.5 / +1.0, sign flips between seeds |
| LSH 12-bit / 16-bit | −4.4 / −10.6, negative in every seed |

**What each index costs** (p50 latency in ms, and for LSH the average number of candidates re-ranked out of 100,000):

| Setting | bow | rnn | lstm | gru | transformer | lstm_last |
|---|---:|---:|---:|---:|---:|---:|
| Flat | 7.5 | 7.1 | 6.5 | 6.8 | 6.9 | 11.5* |
| HNSW efSearch 64 | 0.41 | 0.40 | 0.30 | 0.31 | 0.38 | 0.35 |
| IVF nprobe 16 | 0.55 | 0.77 | 0.53 | 0.64 | 0.70 | 0.74 |
| LSH 12-bit: ms | 50 | 78 | **3.6** | 34 | 123 | 68 |
| LSH 12-bit: candidates | 61,824 | 99,976 | **4,836** | 37,707 | 99,998 | 47,229 |
| LSH 16-bit: ms | 28 | 100 | **0.8** | 13 | 121 | 56 |
| LSH 16-bit: candidates | 35,372 | 99,815 | **1,260** | 16,778 | 99,988 | 27,893 |

\* Flat cost does not depend on the encoder at equal dimension; the other encoders' Flat timings (6.5–7.5 ms) are representative.

**ANN Recall@10** (how much of its own exact top-10 each encoder keeps), HNSW efSearch 16:

| bow | rnn | lstm | gru | transformer | lstm_last |
|---:|---:|---:|---:|---:|---:|
| 0.882 | 0.875 | **0.947** | 0.864 | 0.946 | 0.938 |

**Answer: yes, with the graph and cluster indexes the best encoder keeps winning.** The comparison has to be made at equal *cost*, not equal settings.

1. **HNSW: the LSTM wins at every setting, and its lead grows as the index gets more approximate.**
   - The lead over GRU is about 1 point under exact search, but 3 → 5 → 10 → 11 points as `efSearch` drops from 256 to 8, positive in every seed.
   - The reason is geometry. LSTM vectors are spread out: two random questions have cosine 0.22, against 0.59–0.99 for the other encoders (report §10.1). This gives the HNSW graph well-separated neighbourhoods to navigate.
   - At efSearch 16 the LSTM keeps 94.7 % of its exact top-10, while GRU/RNN/BoW keep only 86–88 %. A cheap HNSW therefore hurts the clustered encoders much more.
   - At efSearch 64 (0.3 ms), LSTM + HNSW (0.788) still beats every other encoder even when *they* use exact search, except GRU-exact (0.789), which is 20× slower.
2. **IVF: the ranking stays the same at the top, but LSTM and GRU become a tie.**
   - LSTM ≈ GRU (within ±1 point; the sign varies by seed) and both stay clearly above RNN, BoW, Transformer and LSTM-last at every `nprobe`.
   - With very few probes (nprobe 1, under 0.2 ms) every encoder collapses to recall 0.34–0.48. The cluster probing, not the encoder, is then the bottleneck.
   - The bottom of the ranking never changes under HNSW or IVF: Transformer and LSTM-last are last everywhere.
3. **LSH: the ranking flips, but only because LSH does not approximate the same amount for every encoder.**
   - Random-hyperplane LSH puts vectors that lie in a narrow cone into the *same* buckets.
   - For the clustered encoders the "candidates" are most of the corpus: RNN 99,976 and Transformer 99,998 of 100,000. LSH then degenerates into slow brute force (78–123 ms, 10–20× *slower* than Flat), which is why its recall equals the exact recall.
   - For the well-spread LSTM, LSH actually prunes: 4,836 or 1,260 candidates, at 3.6 or 0.8 ms. So the LSTM is the *only* encoder paying LSH's real accuracy price (ANN recall 0.73 / 0.51).
   - At similar latency the LSTM still wins. LSTM + LSH-16 (0.8 ms) gets 0.644, but LSTM + HNSW at a similar 0.9 ms gets 0.798, far above anything the other encoders reach at that speed.

**Conclusion.**
- With a properly tuned approximate index (HNSW at efSearch 64, 0.3 ms, or IVF at nprobe 16–64), the best encoder still wins. With HNSW it wins by *more* than under exact search, because a good encoder also produces a geometry that ANN indexes search more easily.
- Rankings measured with a fixed LSH configuration are misleading: LSH's effective cost varies by 100× between encoders. Encoders must be compared at matched latency or matched candidate count.
- Production choice for this project: **LSTM + HNSW (efSearch 64)**. It gives Recall@10 0.788 at about 0.3 ms per query on 100k (0.703 at 0.32 ms on 500k, see Q5).

Raw results: `results/member1/questions/q7_seed_level.csv` and `q7_summary.csv`.
