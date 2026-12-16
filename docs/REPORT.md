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
- Frozen GloVe-300 with a train-only vocabulary; d = 256. Contractions are split the way GloVe was trained (*don't* → *do* + *n't*, *what's* → *what* + *'s*): GloVe has the pieces but not the whole forms, so this cut unknown tokens from 2.85 % to 2.07 %.
- Siamese network (shared weights) with a margin contrastive loss on 87,339 training pairs: AdamW, early stopping on validation Recall@10.
- Every run took under 3 minutes of its 40-minute budget.

**Reporting.**
- Test Recall@10, mean ± std over seeds 42/43/44.
- Latency is per single query after warm-up, with FAISS on one CPU thread.
- 15 automated invariant checks and 90+ unit tests guard the protocol.

## 2. Results

**Table 1.** Test Recall@10 on the 100k corpus. *CI*: 95 % bootstrap interval over queries. *Latency*: search
p50 at 100k. Encoding a query with the LSTM takes about 1 ms more on CPU.

| Encoder | Exact Recall@10 | 95 % CI | Exact search | HNSW (efS 64) Recall@10 | HNSW search | Shuffle drop | Params |
|---|---:|---|---:|---:|---:|---:|---:|
| **LSTM (mean)** | **0.812 ± 0.010** | 0.792–0.831 | 5.7 ms | **0.797 ± 0.010** | 0.23 ms | 11.2 pts | 571k |
| GRU | 0.793 ± 0.005 | 0.771–0.814 | 5.6 ms | 0.733 ± 0.008 | 0.21 ms | 8.4 pts | 429k |
| RNN | 0.780 ± 0.006 | 0.758–0.801 | 5.7 ms | 0.725 ± 0.001 | 0.25 ms | 2.0 pts | 143k |
| BoW (GloVe mean) | 0.762 | 0.738–0.785 | 6.9 ms | 0.698 | 0.28 ms | 0.0 pts | 0 |
| Transformer | 0.638 ± 0.010 | 0.615–0.662 | 5.7 ms | 0.631 ± 0.009 | 0.23 ms | 6.3 pts | 1.13M |
| LSTM (last state) | 0.630 ± 0.003 | 0.605–0.654 | 6.0 ms | 0.621 ± 0.004 | 0.23 ms | — | 571k |
| LSTM (max)† | 0.797 ± 0.008 | 0.779–0.815 | — | — | — | — | 571k |

† Pooling variant, not in the index sweep. For 2 of 3 seeds its best checkpoint is the *untrained* network (§3).

**Headline (the "done when" criterion).** At **500k** questions, LSTM + HNSW answers a typed question **end to end
(encode + search) in 1.38 ms p50 / 1.93 ms p95**, with Recall@10 = 0.705. Exact brute force at 500k takes
34.2 / 40.5 ms (Recall@10 0.725). Both meet the 50 ms target, but brute force has only about 10 ms of headroom.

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
- The gated recurrent encoders lead, and **the LSTM is significantly ahead of the GRU** (paired bootstrap difference +1.9 pts, CI +0.4 to +3.3, p = 0.010). It also beats the RNN (+3.2, p < 0.001) and BoW (+5.0, p < 0.001).
- The parameter-free GloVe average is a strong baseline. A plain RNN does not beat it significantly (+1.8, CI includes 0).
- The Transformer has the most parameters and is 17 points behind. Its vectors collapse into a narrow cone (random pairs have cosine 0.996, against 0.25 for the LSTM). With 87k pairs and 1–2 useful epochs, self-attention trained from scratch is data-starved; the recurrent inductive bias generalises better at this scale.
- All trained models reached peak validation recall within 1–4 epochs while training loss kept falling. The loss works on raw Euclidean distance but retrieval ranks by cosine, and that mismatch limits how far training helps.

**Word order (Fig. 2a).**
- BoW is unchanged by shuffling, by construction. That exact zero doubles as a correctness check.
- The better the encoder, the more it relies on order: LSTM −11.2, GRU −8.4, Transformer −6.3, RNN −2.0 pts.
- Shuffled, the LSTM (0.699) and GRU (0.708) fall *below* order-blind BoW (0.762). Their advantage over BoW is built from order-dependent features, which actively hurt when order is destroyed.

**Length (Fig. 2b).**
- The Transformer is separated at every length, so its weakness is general, not length-related.
- Up to 8 tokens, RNN, LSTM and GRU overlap within seed noise. At **9–16 tokens the LSTM separates** in every seed (0.807 against 0.775 for the GRU and 0.770 for the RNN).
- Beyond 16 tokens: GRU 0.767, LSTM 0.746, RNN 0.686. This bucket has only 105 queries, and the GRU–LSTM order flips between seeds.
- The plain RNN falls below BoW (0.710) on long questions in 2 of 3 seeds. That is the vanishing-gradient signature of ungated recurrence: early words fade before the end of the sequence. Gates keep them.

**Pooling (Fig. 2c).**
- Mean pooling beats the last hidden state in every bucket and every seed. The gap grows from +12 pts (1–8 tokens) to **+35 pts on questions of 17+ tokens** (0.746 vs 0.393).
- The last state must carry the whole question through every recurrent step and is biased towards the final, often generic words ("…in India?").
- Mean pooling gives every token a direct path to the sentence vector, and gives the gradient a direct path back to every token.
- **Max pooling scores well without learning.** It reaches 0.797 (1.5 pts below mean, not significant: p = 0.08), and 0.791 on long questions. But for seeds 42 and 44 the best validation score came *before any training*: a randomly initialised LSTM, max-pooled over frozen GloVe, already scored 0.780–0.798. The contrastive loss then lowered it every epoch (seed 42: 0.780 → 0.774 → 0.753). Max over 256 random recurrent features acts as a rich, order-light bag of words, so we do not count it as a learned improvement.

## 4. What decides correctness: the distance

On unit vectors, ‖q − x‖² = 2 − 2·cos and q·x = cos, so all three distances rank identically.
- Cosine and dot gave identical top-10 lists on 100 % of queries; Euclidean on 97.8–99.9 %. The rest are float32 near-ties, and recall is identical.
- On raw vectors, only cosine is safe.
  - **Raw dot product never reproduces the list** (0 % identical) and destroys retrieval (Recall@10 0.00–0.12). It ranks by ‖x‖·cos, so a few long-norm *hub* vectors win every query: for the LSTM, only 2,300–3,050 distinct questions fill 10,000 result slots.
  - Raw Euclidean matches cosine exactly as far as the norms are equal. The Transformer's norms are almost constant (CV 0.002), and 78 % of its lists are identical. The LSTM's norms vary most (CV 0.41), and it loses 4.3 pts.
- **Rule:** normalise, then any of the three is correct. That is also what makes inner-product ANN indexes valid.

**The distance is only defined within one embedding space (Q6).**
- We queried a Transformer-built index with GRU vectors of the same size (256). Nothing failed, because FAISS only checks the dimension, yet **Recall@10 was exactly 0.000** on all seeds, for both Flat and HNSW.
- Results collapsed onto hubs: one item appeared in up to 63 % of all lists, and only 5–10 % of result slots were distinct.
- Each encoder learned its own axes from its own initialisation. The same question's Transformer and GRU vectors have cosine 0.01–0.15, and their own-space neighbourhoods overlap by only 24 %, so no rotation maps one space onto the other.
- An index is bound to the exact checkpoint that built it. Our exports therefore carry a `checkpoint_id`, and the search side refuses mismatched spaces.

## 5. What decides speed: the index

**Scaling (Fig. 2d, LSTM, 3 seeds).**
- *Brute force* pays at query time: O(N·d) per query. Latency grows about 10× per 10× data, from 0.52 ms at 10k to 28.3 ± 0.1 ms p50 at 500k. Build time is trivial (2 s), and memory is 1,032 B per vector.
- *HNSW* pays at build time and in memory instead. Its greedy descent through a navigable small-world graph visits roughly O(log N) nodes, so latency grows only about 1.6× per 10× data (0.35 ms at 500k, about 80× faster than brute force). But graph construction is super-linear (143 s at 500k, about 36× per 10×), and the links add 26 % memory (1,304 B per vector).
- Semantic recall falls from 0.893 to 0.720 between 10k and 500k *even for exact search*. Every relevant item is present at every size, so this is the encoder's discrimination facing 490k more distractors, not an index effect. HNSW adds only a 1.0–2.2 pt gap on top (ANN recall 0.995 → 0.979).

**Does the best encoder still win once the index is approximate? (Fig. 1)** Yes, provided encoders are compared at equal *cost*.
- **HNSW: the LSTM's lead grows as search gets cheaper.** It is about 2 pts over the GRU under exact search, then 4 → 6 → 10 → 12 pts as efSearch drops from 256 to 8.
  - At efSearch 64 the LSTM keeps 98.9 % of its exact top-10, against 95–97 % for GRU, RNN and BoW.
  - This is not simply vector spread: the Transformer, our most clustered encoder, also keeps 99.0 %. What carries the LSTM is a larger exact lead *and* a small ANN loss.
  - LSTM + HNSW at 0.23 ms (0.797) beats every other encoder's *exact* score, including the GRU's (0.793, 24× slower).
- **IVF** keeps the top of the ranking (LSTM ahead of GRU) at every nprobe. With a single probe (under 0.2 ms) every encoder collapses to 0.37–0.49: k-means cell boundaries cut through neighbourhoods, and probing, not the encoder, becomes the bottleneck.
- **LSH appears to flip the ranking, but it doesn't approximate equally.**
  - A random hyperplane separates two vectors with probability θ/π. A table requires all 12 (or 16) bits to match (AND), and 16 tables are OR-ed. That makes a steep collision curve *in angle*.
  - Encoders whose vectors lie in a narrow cone (RNN, Transformer) put almost the whole corpus into the query's buckets: 99,560–99,999 of 100,000 candidates. LSH then degenerates into brute force that is about 12× slower than Flat, which is why its recall equals the exact recall.
  - Only for the well-spread LSTM does LSH prune (1,206–5,072 candidates), so only the LSTM pays LSH's accuracy price.
  - Fixed LSH settings therefore give each encoder a different budget; Fig. 1 compares them at matched latency instead.

**Chosen configuration:** LSTM, mean pooling, cosine on normalised vectors, HNSW (M 32, efSearch 64).
- At 100k: 0.797 Recall@10 at 0.23 ms.
- At 500k: 0.705 at 1.38 ms end to end.
- For a higher recall ceiling, raise efSearch (0.808 at efSearch 256, 0.65 ms). The remaining gap to perfect recall is the encoder's, not the index's.

## 6. Limitations

- **Labels are incomplete.** Relevance means *direct* labelled duplicates, so unlabelled true paraphrases count as misses, and absolute recall is a lower bound.
- **The long-question bucket is small.** The test set has 105 queries of 17–32 tokens and none of 33 or more.
- **The loss was fixed by the brief.** A cosine-based loss or in-batch negatives would likely help most for the Transformer, and might let max pooling learn instead of degrade.
- **500k runs used the LSTM only**, because that experiment concerns the index.
