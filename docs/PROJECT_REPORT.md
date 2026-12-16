# Semantic Similarity Search on Quora Question Pairs: Project Report

**Course:** Big Data Analytics (FA26).
**Report date:** 2026-12-16.
**Measurement status:** every number below was measured on the real QQP data, unless a section says otherwise.

Companion documents:

| Document | Contents |
|---|---|
| [`IMPLEMENTATION_GUIDE.md`](IMPLEMENTATION_GUIDE.md) | A guided tour of the code, file by file and function by function |
| [`QUESTIONS.md`](QUESTIONS.md) | Measured answers to the seven project questions |
| [`member1.md`](member1.md) | Member 1 command reference |
| [`SPEC_MEMBER1.md`](SPEC_MEMBER1.md) | Member 1 implementation specification (team-internal) |
| [`../README.md`](../README.md) | **Reproduction guide**: setup and the command behind every number |
| [`../search/README.md`](../search/README.md) | Member 2 code, commands, and the post-review fixes |
| [`../results/README.md`](../results/README.md) | What each results folder contains and which command produced it |

**How the method sections (§3–§9) are written.** Each one explains:
1. **the idea** in plain words;
2. **an example**, from the real data where possible;
3. **how it is done**, with the code location;
4. **why** it was done this way.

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

**Task.** A user types a question. The system returns the 10 most similar questions from a corpus of up
to 500,000 Quora questions, fast enough for interactive use: under **50 ms** per query.

**The central idea: turn text into vectors.**
- A neural network, the **sentence encoder**, turns every question into a list of 256 numbers, called an **embedding**.
- It is trained so that questions with the same meaning get embeddings pointing in nearly the same direction.
- "Find similar questions" then becomes "find the nearest vectors". That is a geometry problem, which vector-search libraries (FAISS) solve very fast.

```
 "How do I learn Python?"
        │
        ▼
 tokenizer ──► words ──► frozen GloVe word vectors (300 numbers each)
        │
        ▼
 sentence encoder (BoW / RNN / LSTM / GRU / Transformer) ──► one vector (256 numbers; 300 for BoW)
        │
        ▼
 vector index over the corpus (Flat / HNSW / IVF / LSH) ──► 10 nearest vectors ──► 10 question IDs ──► texts
```

**Vocabulary used throughout the report:**

| Term | Meaning |
|---|---|
| **Query** | A question we search *with*. There are 1,000 validation and 1,000 test queries. |
| **Corpus** | The questions we search *in*: 10k, 100k or 500k. Queries are never part of it. |
| **Target / relevant question** | A corpus question labelled by humans as a duplicate of the query, i.e. a correct answer. |
| **Variant** | One encoder design: `bow`, `rnn`, `lstm`, `gru`, `transformer`, `lstm_last`. |
| **Seed** | The random starting point of a training run. Every variant is trained 3 times (seeds 42, 43, 44), and results are given as mean ± standard deviation. |
| **Semantic Recall@10** | Of a query's true duplicates, the fraction found in its top 10, averaged over queries. It measures **retrieval quality**. |
| **ANN Recall@10** | Of the 10 results an *exact* search returns, the fraction an *approximate* index also returns. It measures only **index accuracy**. |

**What the project compares.** Five encoder families and four index types, to answer:
- which representation retrieves true duplicates best;
- what the encoders actually rely on (word order, question length, pooling);
- what approximate search costs in accuracy, and saves in time, as the corpus grows.

**Headline results** (test split, 100k corpus, mean ± sample std over seeds 42/43/44):

| | Result |
|---|---|
| Best encoder | **LSTM with mean pooling**, Recall@10 = **0.812 ± 0.010**, significantly ahead of the GRU (p = 0.010) |
| Runners-up | LSTM with max pooling 0.797 (untrained for 2 of 3 seeds, §6), GRU 0.793, RNN 0.780 |
| GloVe-average baseline | 0.762 |
| Transformer | 0.638 |
| LSTM last-state pooling | 0.630 |
| Latency | **1.38 ms p50 / 1.93 ms p95 end to end at 500k**: typed text → LSTM on CPU → HNSW, with Recall@10 0.705. Exact brute force at 500k takes 34 / 40 ms. The target is under 50 ms. |

---

## 2. Team split and the file contract

| | Member 1: representation learning | Member 2: similarity search |
|---|---|---|
| Code | `src/`, `experiments/`, `configs/base.yaml` + variant files | `search/`, `configs/default.yaml` |
| Owns | Data preparation, tokenizer, vocabulary, encoders, training, exact evaluation, embedding export, E1/E3/E4 | Flat/HNSW/IVF/LSH indexes, metrics, benchmarks, E2/E5/E6/E7, live config swap |
| Depends on | PyTorch, FAISS (exact evaluation only) | NumPy, FAISS (no PyTorch) |

**The two halves share files, not code.**
- Member 1 runs the encoder once over every question and saves the vectors under `artifacts/`. Member 2 only reads those files.
- This let each member work and test independently. Member 2 built the search engine on synthetic vectors before any model existed.
- The search engine also stays light: it needs no deep-learning library.

```
artifacts/
├── corpus.csv                 qid,text       (all indexable questions, in nested-subset order)
├── queries.csv                qid,text,split (1000 validation + 1000 test)
├── ground_truth.json          {"<query qid>": [relevant corpus qids, ...]}
├── split_manifest.json        counts, policies, 15 invariant checks, SHA-256 fingerprints
├── subsets/corpus_{10000,100000,500000}.npy     nested ID lists
└── embeddings/<variant>/seed_<s>/
    ├── corpus_embeddings.npy  float32 (N, d), raw, not normalized
    ├── corpus_ids.npy         int64 (N,)      question ID of each row, same order
    ├── query_embeddings.npy   float32 (2000, d)
    ├── query_ids.npy          int64 (2000,)
    └── metadata.json          encoder, seed, dim, checkpoint_id, normalized=false, source, sha256 of every array
```

**Design decisions in the contract:**
- **Vectors are exported raw, not scaled to length 1.** Scaling (normalization) is a search-time choice. Keeping raw vectors makes the metric comparison of question 2 possible.
- **Each export records the `checkpoint_id` of the model that produced it.** This is a SHA-256 fingerprint of the trained weights.
  - Vectors from two different models live in different "coordinate systems", even if both have 256 numbers.
  - The fingerprint lets the code refuse to mix them; that failure mode is the subject of question 6.

---

## 3. Data: cleaning, splits, queries and ground truth

### 3.1 Source

Kaggle *Quora Question Pairs* (`questions.csv`, SHA-256 `6c821a0b…0f26`):
- 404,351 labelled rows `(id, qid1, qid2, question1, question2, is_duplicate)`;
- `is_duplicate = 1` means humans judged the two questions to be paraphrases.

Example row:

| qid1 | qid2 | question1 | question2 | is_duplicate |
|---|---|---|---|---|
| 1 | 2 | What is the step by step guide to invest in share market in india? | What is the step by step guide to invest in share market? | 0 |

The file is a list of *pairs*. We need two other things:
- a list of **distinct questions**, to search over;
- a list of **labelled edges**, to train on and to define correct answers.

### 3.2 Cleaning (`src/data/preprocess.py`)

**Text normalization.**
- Unicode NFC, so the same accented letter is always one character.
- Trim, and collapse internal whitespace.
- Case, punctuation and numbers are **kept**, because removing them can change meaning ("Is it safe?" vs "Is it not safe?").
- Lowercasing happens only in the tokenizer and in the key used to detect duplicate texts.

**A data defect we had to resolve: ID reuse.** The file contains 789,797 distinct question IDs but only
537,178 distinct texts, and **13,698 IDs are attached to two unrelated questions**. For example:
- qid 902 is both "Is it possible to travel faster than light?" and "Who are all of the Quora employees?";
- qid 907 is both a question about POCSO law and "How do I learn Python?".

If we trusted the IDs, these unrelated questions would be merged into one, and their pairs would become nonsense.

The spec's default (`id_conflict_policy: error`) is to stop on such a conflict, which would make the
dataset unusable. We implemented a deterministic **`text_identity`** policy instead:
1. Each side of each pair is identified by its *text*, not its ID.
2. An ID's primary text is the text where the ID first occurs, ordered by `(pair_id, side)`.
3. Each text keeps the smallest original ID whose primary text it is. Otherwise it gets a fresh ID above the original range; 11,559 texts got fresh IDs.
4. All 18,901 re-bound occurrences are listed in `data/processed/qid_conflicts.csv` for audit.

The result is **537,178 canonical questions**, matching the commonly cited QQP size. This policy still needs
team or instructor sign-off (see §13).

**Edges.**
- Each labelled pair is stored once, as an unordered edge `(smaller qid, larger qid)`.
- Cleaning removed four kinds of edge:

| Removed | Count | Why |
|---|---|---|
| Invalid rows (empty text) | 2 | nothing to embed |
| Self-pairs after text merging (5 of them labelled negative) | 37 | a question paired with itself carries no information |
| Edges with contradictory labels (both 0 and 1 for the same pair) | 10 | we cannot know which label is right, so we don't guess |
| Repeated identical rows (forward or reversed) | 516 | would count the same pair twice |

After cleaning: **403,776 edges, of which 148,776 are positive** (duplicates).

### 3.3 Leakage-safe split (`src/data/split.py`)

This is the most important correctness step: if it is wrong, every number in this report is wrong.

#### The problem: leakage

We want to measure whether the model finds paraphrases **it has never seen**. Suppose we split the *pairs*
randomly into 80 % train and 20 % test:

> Training contains the pair **A ≡ B**. The test asks "find the duplicates of A", and the answer is B. The
> model was trained to put A and B close together, so it answers from memory. The score looks excellent
> and measures nothing.

Leakage can also be **indirect**. If training contains A ≡ B and B ≡ C, the model pulls all three
together, so testing "A → C" is also memorised. A correct split must therefore make sure that **no chain
of duplicate labels connects a training question to a test question**.

#### Step 1: group connected questions (union-find)

Picture each question as a dot and each **duplicate** edge as a line between two dots. A *group* (a
"connected component") is everything you can reach by following lines:

```
 A ── B ── C        D ── E        F        G
   group 1          group 2    group 3  group 4     (F and G have no labelled duplicate)
```

- **Only duplicate edges count.** A "not duplicate" label doesn't tie two questions together.
- **How the code builds the groups: union-find.**
  - Every question starts as its own group, and each duplicate edge merges the two groups it touches.
  - A group's ID is its smallest question ID.
- **Real numbers:**
  - 537,178 questions form **448,102 groups**;
  - 387,722 questions have no labelled duplicate (groups of 1);
  - 48,187 groups have 2 questions and 7,241 have 3;
  - the largest group has 108.
- **Safety check: no giant group (`max_group_fraction = 5 %`).**
  - **Why a giant group is a problem.** A group can never be split (that would be leakage), so it must go
    *whole* into one split. 5 % of 537,178 is about 26,900 questions, while validation and test hold about
    53,700 each. A group that big would make up half of whichever held-out split received it, so that split
    would mostly measure one cluster. Putting it in train instead would remove a large region of the data from evaluation.
  - **A giant group usually signals bad labels.** Duplicate chains drift: "lose weight" ≡ "lose weight fast" ≡
    "fastest way to get fit" ≡ "get fit at the gym" ≡ "build muscle at the gym"… Each link is plausible, but
    union-find follows all of them and can join thousands of unrelated questions into one "group".
  - **So the program stops** with an error instead of producing a skewed or leaky split silently. A human must look at the data first.
  - **In our data the check passed easily.** The largest group has 108 questions (0.02 %), about 250 times below the limit.

#### Step 2: assign whole groups to train / validation / test

1. The groups are shuffled with a fixed seed.
2. Each group in turn goes to the split that is **furthest below its target**: 80 / 10 / 10 % of the *questions*. This is a *largest-deficit greedy* fill.
   - Example: train holds 79.9 % of its share and test 9.8 %. Test is further behind, so the next group goes to test.
3. Achieved: **80.0 / 10.0 / 10.0 %**, i.e. 429,743 / 53,718 / 53,717 questions.

**Why this removes leakage.** A group is never cut in two, so no duplicate edge, direct or indirect, connects
two splits. The 86,519 labelled pairs whose two questions ended up in different splits are all
"not duplicate" pairs (otherwise they would be in the same group). They are not used for training.

#### Step 3: choose the queries

**Goal.** Pick 1,000 validation and 1,000 test questions to search *with* (queries), and record each one's
correct answers (targets). Two facts constrain the choice:
1. **A query is removed from the corpus.** Otherwise it would find itself at rank 1, a free point that means nothing.
2. **A query's answers must stay in the corpus.** Otherwise the system cannot possibly find them, and the
   query would score 0 through no fault of the model.

**The rules, each with its reason:**

| Rule | Reason |
|---|---|
| **1.** A query must be in the right split (validation or test) and have **at least one labelled duplicate** | recall = found / number of answers; with 0 answers there is nothing to test (0/0) |
| **2.** When a question is chosen as a query, its direct duplicates are **reserved** as its answers | they are guaranteed to stay in the corpus |
| **3.** A reserved question is **skipped** as a candidate | if an answer also became a query, it would leave the corpus (fact 1), and the first query could never find it (fact 2) |

The code also skips a candidate *whose duplicate is already a query*. Since duplicates work both ways,
rule 3 already catches this case; it is a second safety net for the same principle: **a question is
either a query or an answer, never both.**

**Worked example.** Lines mean "labelled duplicate":
```
 A ── B ── C        D ── E        F
```
F has no duplicate, so it is never a candidate (rule 1). After the seeded shuffle the candidates are
visited in the order B, A, D, E, C:

| Visit | Already reserved? | Decision | Reserved afterwards |
|---|---|---|---|
| **B** | no | ✅ **query**; its duplicates A and C become its answers | A, C |
| **A** | yes (B's answer) | ❌ skip: as a query it would leave the corpus, and B could never find it | A, C |
| **D** | no | ✅ **query**; its answer is E | A, C, E |
| **E** | yes (D's answer) | ❌ skip | A, C, E |
| **C** | yes (B's answer) | ❌ skip | A, C, E |

Result: the queries are B and D (removed from the corpus), and the ground truth is `B → [A, C]`,
`D → [E]` (all kept in the corpus). The program continues until it has 1,000 queries, separately in the
validation and in the test split.

**Real example** (validation query 536, from a group of 4 questions):
```
QUERY  536    "How much time does it take to learn Android app development from scratch?"   ← chosen (rule 1)
target 535    "How many months does it take to gain knowledge in developing Android apps from scratch?"  ← reserved (rules 2, 3)
target 36748  "How long does it take for a complete beginner to learn how to develop android apps?"
target 67973  "How long does it take to learn how to develop an Android app?"
```
`ground_truth.json` stores `"536": [535, 36748, 67973]`. If the system's top 10 contains 2 of these 3,
the recall for this query is 2/3.

**Why 1,000 queries per split, and not the whole validation/test data?**
- **Where the number comes from.** The official project description does not fix a number; it requires
  *the same test queries for every variant*. The 1,000 / 1,000 comes from the team specification (`docs/SPEC_MEMBER1.md` §4.3).
  The official description does require the 10k → 500k scaling run, which is what makes the next two points binding.
- **Most held-out questions cannot be queries.** Of 53,717 test questions, only 15,181 have a labelled duplicate. Because of rule 3, at most **6,687** of those can be queries; the rest must be answers. The same holds for validation (at most 6,671).
- **All answers must fit in the 10k corpus.**
  - 2,000 queries need 3,660 targets, leaving 6,340 distractors in the 10k.
  - Using the maximum (13,358 queries) would need 16,885 targets, more than the whole 10k corpus.
  - Already at about 5,000 queries, the 10k would be almost all answers and the benchmark would be meaningless. The code stops if the targets exceed the smallest corpus.
- **1,000 queries are precise enough.**
  - The standard error of LSTM test recall over 1,000 queries is ±0.011, the same size as the seed-to-seed spread (±0.010).
  - All models use the same queries, so comparisons between them are tighter than that.
- **Cost:** latency is timed one query at a time, 3 times, for every index setting. 6.7× more queries would turn the E7 sweep from hours into about a day.

#### Step 4: ground truth (what counts as a correct answer)

- **Relevance is defined by direct duplicate edges only**, with no transitive closure.
  - If X is connected to the query only *through* another question, X does not count as a correct answer, even though it is probably a paraphrase.
- In total: **3,660 targets**, 1.88 relevant questions per query on average, maximum 32.
- 39 queries have more than 10 relevant questions, so their Recall@10 can never reach 1.
- QQP labels are incomplete: many true paraphrase pairs were never labelled. Some retrieved questions are
  therefore correct but counted as misses, and **our recall is a lower bound** on the true quality.

#### Step 5: nested corpus subsets

The corpus is what we search *in*. **Queries are never in it**: a query would always find itself at rank 1.

**In plain words: 10k / 100k / 500k are not a train/test split.** Two different things are easy to confuse:

| | What it decides | Sizes |
|---|---|---|
| **The split** (steps 1–3) | the *role* of each question: training data, validation query, or test query | 80 / 10 / 10 % of the groups |
| **The corpus size** (this step) | *how big the haystack is*: how many questions a query is compared against when we search | 10,000 / 100,000 / 500,000 |

A test query is searched against one corpus, and the system returns the 10 closest questions from it.
The three sizes are three nested versions of that haystack: the same answers each time, plus more and more
*distractors* (filler questions that are not the answer to any query).

**Why three sizes:**
- **100k is the main development size.** The course brief says to develop on 100k, and all encoder comparisons (Q1–Q4, Q6, Q7, the main results table) use it.
- **10k → 100k → 500k is the scaling experiment (Q5): what does 10× more data cost?**
  - Brute force compares the query with *every* item, so it gets about 10× slower per step: 0.5 → 5.7 → 28 ms.
  - HNSW barely slows down (0.35 ms at 500k), but takes longer to build (143 s at 500k).
  - Recall drops as the corpus grows (0.893 → 0.812 → 0.720), *even with exact search*. The answers are identical at every size; there are simply more look-alike distractors competing for the 10 places.
- **500k is the "done when" test:** the best configuration must answer in under 50 ms at 500k. Ours takes 1.38 ms end to end.

**Example.**
- Test query: *"Is Volkswagen a good reliable car?"*. Its labelled duplicate is one of the 3,660 targets, so it sits in the first positions of the list and is in all three corpora.
- At **10k**, it competes with about 10,000 other questions, few of them about cars: easy to rank in the top 10.
- At **500k**, hundreds of similar car questions ("Is Audi reliable?", "Which car brand is most reliable?"…) compete for the same 10 places: harder.

**Link to the 1,000-queries choice.** Every answer must fit inside the *smallest* corpus (10k). The 1,000 + 1,000
queries need 3,660 answers, which fits. Using every eligible query (about 6,700 per split) would need 16,885
answers, more than the whole 10k corpus (see "Why 1,000 queries per split" in step 3).

**How the corpus is built.** All non-query questions are placed into **one ordered list**, and the 10k / 100k / 500k corpora are its
first 10,000 / 100,000 / 500,000 entries:

```
position:  0 ......... 3,659 | 3,660 ...................................... ~430,000 | ....... 535,178
           all 3,660         | training questions, added pair by pair,               | remaining validation/test
           targets           | then the remaining training questions                | questions (non-query)
```

The order is:
1. **all 3,660 targets**, so every query has all its answers even in the 10k corpus;
2. **training questions, two at a time, as pairs**, following a seeded shuffle of the training pairs;
3. the remaining training questions;
4. the remaining held-out (validation/test) questions that are not queries.

**Why prefixes:**
- 10k ⊂ 100k ⊂ 500k, and every answer is present at every size.
- When the corpus grows, the only thing added is more *distractors* (wrong answers competing for the 10 places).
- So the recall drop from 10k to 500k (question 5) measures how well the **encoder** separates questions, not answers going missing.

**Why pairs are added two at a time ("pair-aware fill").** Step 2 keeps **87,339 labelled training pairs**
inside the 100k development corpus: 51,440 positive and 35,899 negative, covering 96,339 questions.
Filling the 100k with randomly chosen training questions would keep only about 16k complete pairs, because
most pairs would have one question inside and one outside. 35,178 questions don't fit in the 500k and are unused.

**Training pairs:** the labelled pairs with **both** questions in the train split **and** in the 100k corpus.
Training questions also appear in the search corpus; that is fine, because every query and every target
comes from validation/test groups the model never saw.

#### Step 6: integrity checks

All **15 invariant checks** recorded in `split_manifest.json` pass. If any one fails, the program stops before writing anything.

| Check | Guarantees |
|---|---|
| `no_group_crosses_splits` | every group is entirely in one split (no leakage) |
| `no_heldout_ids_in_train_pairs` | no validation/test question is used in training |
| `queries_outside_index` | no query is in any corpus |
| `targets_in_smallest_subset` | every answer is in the 10k corpus, so also in 100k and 500k |
| `query_not_own_target` | a query is never its own answer |
| `nested_subsets`, `exact_subset_sizes`, `subset_ids_unique` | 10k ⊂ 100k ⊂ 500k with exact sizes and no repeats |
| `exact_query_counts`, `queries_in_correct_split` | exactly 1,000 validation and 1,000 test queries, each in its own split |

The remaining checks cover unique IDs, valid pair references, contradiction-free edges, non-empty targets,
and training endpoints inside the 100k corpus.

#### Why validation and test are kept apart

- **Validation queries are used during training**, to pick the best epoch and decide when to stop. A score used to make a decision is slightly optimistic.
- **Test queries are used only for the final numbers**, because no decision was ever made with them.

#### Reproducibility

`SeedSequence(42).spawn(6)` creates six independent random streams, one per step:
1. groups;
2. validation queries;
3. test queries;
4. pair order;
5. rest of train;
6. rest of held-out.

Changing one step never changes another. The same input file gives **byte-identical** splits on every
machine, and the SHA-256 fingerprints in the manifest prove it.

---

## 4. Text processing: tokenizer, vocabulary, GloVe

**The idea.** A network reads numbers, not text. So each question goes through these stages:
1. text;
2. a list of **tokens** (words and punctuation);
3. a list of **token IDs** (positions in a vocabulary);
4. a list of **word vectors** (GloVe);
5. the encoder.

**Example.**
```
"What's the best way to learn C++?"
  → tokens:      what's | the | best | way | to | learn | c | + | + | ?
  → token IDs:   one integer per token (an unknown word becomes 1 = <UNK>)
  → GloVe:       10 vectors × 300 numbers
```

| Component | Choice | Why |
|---|---|---|
| Tokenizer | Lowercase, NFC, fold ’ to '; split contractions GloVe-style (*don't* → `do` `n't`, *what's* → `what` `'s`, also `'m` `'re` `'ve` `'ll` `'d`); otherwise a word (other apostrophes stay inside, *o'neill*) or one punctuation mark | GloVe has `n't` and `'s` but not *don't* or *what's*, so whole contractions would all be `<UNK>`; "?" is kept, because it marks a question |
| Length | At most 64 tokens; longer questions keep their first 64. 513 of 537,178 questions are truncated; no test query is. | bounds memory and time |
| Special IDs | `<PAD>` = 0, `<UNK>` = 1 | padding for batching; one shared token for unknown words |
| Vocabulary | **Train-only**: tokens of the 96,339 questions in `train_pairs.csv` that exist in GloVe. Size 29,644. | no test words leak into the model |
| Word vectors | GloVe 6B 300d (`glove.6B.300d.txt`, SHA-256 `a12599d4…`), **frozen** during training | spec requirement; keeps the trainable part small |
| `<PAD>` row | All zeros | padding must carry no signal |
| `<UNK>` row | `default_rng(42).standard_normal(300) × 0.05` (small and fixed) | 5,124 training token types not in GloVe share it |
| UNK rate | Train 1.80 %, validation 2.07 %, test 2.07 % (2.55 / 2.82 / 2.85 % before contractions were split) | out-of-vocabulary text is not a major factor |
| Cache | Every question is tokenized once into `token_cache.npz` (flat IDs + offsets + original lengths) | training and evaluation never re-tokenize |

**What GloVe is.** A public table that gives each English word a 300-number vector, learned from 6 billion
words of text. Words used in similar contexts get similar vectors ("car" is close to "vehicle"). Our
encoders start from this knowledge rather than learning words from 87k pairs.

**Padding and the mask.** Questions in a batch have different lengths. Shorter ones are padded on the
*right* with `<PAD>`, and a boolean **mask** marks the real positions:
```
[ how  do  i   learn python ?     ]     mask  [T T T T T T]
[ is   x   safe ?   <PAD>  <PAD>  ]           [T T T T F F]
```
Every encoder uses the mask so that padding never changes a sentence's vector (§5).

**Why train-only.** Building the vocabulary from all questions would let test-split words shape the
model. The small gap between train and test UNK rates (1.80 % vs 2.07 %) shows this costs little.

---

## 5. Sentence encoders

**The idea.** After the GloVe lookup, a question is a sequence of word vectors. The encoder turns that sequence
into **one** sentence vector. The variants differ only in *how* they combine words.

All encoders:
- share the frozen GloVe layer (8,893,200 frozen numbers = 29,644 words × 300);
- share the mask convention (`True` = real token);
- output **raw** vectors.

| Variant | How it builds the sentence vector | Pooling | Output dim | Trainable params |
|---|---|---|---:|---:|
| `bow` | **Average of the word vectors.** No learning at all. | mean | 300 | 0 |
| `rnn` | Reads words left to right, updating a 256-number "memory" with a simple tanh cell (Elman RNN), using packed sequences | mean | 256 | 142,848 |
| `lstm` | Same, with an **LSTM** cell: input, forget and output *gates* decide what to keep, so it remembers longer | mean | 256 | 571,392 |
| `gru` | Same, with a **GRU** cell: a lighter LSTM with 2 gates | mean | 256 | 428,544 |
| `transformer` | Linear 300→256; sinusoidal position codes; 2 encoder layers (4 heads, FFN 512, GELU, dropout 0.1). **Every word attends to every other word at once**, with a padding mask. | mean | 256 | 1,131,264 |
| `lstm_last` | The same LSTM, but the sentence vector is the **memory after the last real word** | **last** | 256 | 571,392 |

**Where the parameter counts come from.**
- The RNN has one weight set: (300 + 256) × 256 weights + 2 × 256 biases = 142,848.
- The LSTM has four (three gates and a candidate memory), so 4 × 142,848 = 571,392.
- The GRU has three, so 428,544.
- The Transformer adds the 300→256 projection, then attention and feed-forward weights for 2 layers.

**Pooling** (`src/encoders/pooling.py`) turns one vector per word into one per sentence, using only real tokens:

| Mode | Computes | How padding is excluded |
|---|---|---|
| **mean** | the average of the real words' hidden states | padding is zeroed and the sum is divided by the *true* length |
| **max** | for each of the 256 numbers, the largest value over the words | padding is set to −∞ first |
| **last** | the hidden state at position `length − 1` | reads the last *real* position directly |

**Packed sequences.**
- Recurrent encoders use `pack_padded_sequence`, which tells PyTorch each sentence's true length. The recurrence stops at the last real word and never reads padding.
- Without it, `last` pooling would return the memory *after* the padding, and a sentence's vector would depend on how long its batch-mates were.
- A unit test checks that every encoder gives the same vector for a sentence alone and inside a padded batch.

**Transformer details.**
- The padding mask is passed as `src_key_padding_mask = ~valid_mask`. PyTorch expects True = *ignore*, the opposite of our convention.
- Attention is bidirectional: every word sees the whole sentence.
- The position codes are fixed sine/cosine waves that tell the model word order. Without them, attention alone would ignore order.

**BoW is deterministic.** It has no trainable weights, so seeds 42, 43 and 44 produce exactly the same
model, with the same `checkpoint_id`, and its standard deviation across seeds is 0.

**Inference adapter** (`src/encoders/inference.py`): `load_encoder(checkpoint).encode(list_of_texts)` returns raw float32 vectors.
- It sorts inputs by length into batches (less padding, faster) and restores the original order afterwards.
- It refuses blank input.
- It refuses to load a checkpoint whose vocabulary fingerprint does not match the vocabulary on disk.

---

## 6. Siamese training

**The idea.** Show the model two questions and teach it "these mean the same" or "these don't".

```
question 1 ──► [ encoder f ] ──► z1 ┐
               (same weights)       ├──► D = ‖z1 − z2‖ ──► contrastive loss
question 2 ──► [ encoder f ] ──► z2 ┘
```

**Why "Siamese".** Both questions go through **the same encoder, with literally the same weights**. Every
question is then embedded in one shared space, so comparing two vectors is meaningful. Search depends on this.

**Objective: the margin contrastive loss** on the Euclidean distance `D = ‖f(q₁) − f(q₂)‖`:

```
L = y · D² + (1 − y) · max(0, m − D)²,   y = 1 for duplicates, margin m = 1
```

| Pair | Loss term | Effect on the vectors |
|---|---|---|
| duplicate (y = 1) | D² | pulled together; zero loss only when they coincide |
| non-duplicate (y = 0), closer than 1 | (1 − D)² | pushed apart |
| non-duplicate, already farther than 1 | 0 | left alone ("far enough") |

The margin stops the model from pushing non-duplicates infinitely far apart. The loss is checked against a
hand-computed value (0.40625) in the tests.

| Hyperparameter | Value (fixed in advance for all variants; nothing tuned on test) |
|---|---|
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 |
| Batch size | 128 pairs |
| Gradient clipping | 1.0 (L2 norm), which prevents unstable large updates |
| Epochs | At most 10, with early stopping after 2 epochs without improvement in validation Recall@10 |
| Budget | 40 min wall-clock per variant per seed, including validation and checkpointing |
| Seeds | 42, 43, 44. Each controls weight initialization and data order (per-epoch generator seeded `seed·1000 + epoch`) |
| Training data | The 87,339 train pairs (§3.3) |

**The training loop** (`src/training/trainer.py`):
```
epoch 0: measure validation Recall@10 of the untrained model (reference point)
for epoch 1..10:
    for each shuffled batch of 128 pairs:
        z1, z2 = f(q1), f(q2);  loss = contrastive(z1, z2, y)
        backpropagate, clip gradients to norm 1.0, AdamW step
    validate: encode the 1,000 validation queries and the 100k corpus, exact cosine search, Recall@10
    improved?            → save best.pt
    always               → save latest.pt (weights + optimizer + random state, for resuming)
    2 epochs w/o gain    → stop (patience)
    budget cannot fit another epoch + validation → stop
```

**Model selection uses the task, not the loss.**
- We keep the epoch with the best validation *retrieval* score, because a lower training loss doesn't guarantee better search.
- Non-finite losses or gradients stop the run with an error rather than corrupting it.

**Bookkeeping per run** (`checkpoints/<variant>/seed_<s>/`):
- `best.pt` and `latest.pt` hold the trainable weights only; the frozen GloVe table is reloaded and verified by fingerprint.
- `train_log.jsonl`: one line per epoch.
- `run_meta.json`: status, stop reason, parameter counts, environment, git commit, source hashes, fingerprints.
- The resolved config.

**What happened** (all 18 neural runs finished with status `complete`, stop reason `patience`):

| Variant | Validation R@10 per epoch (seed 42; epoch 0 = untrained) | Best epochs (42/43/44) | Mean time |
|---|---|---|---:|
| rnn | 0.713 → **0.756** → 0.725 → 0.688 | 1, 1, 1 | 60 s |
| lstm | 0.689 → 0.781 → 0.790 → **0.797** → 0.784 → 0.773 | 3, 3, 4 | 111 s |
| gru | 0.689 → **0.778** → 0.767 → 0.777 | 1, 2, 2 | 75 s |
| transformer | 0.470 → **0.612** → 0.569 → 0.566 | 1, 1, 2 | 117 s |
| lstm_last | 0.519 → **0.612** → 0.589 → 0.599 | 1, 2, 3 | 86 s |
| lstm_max | **0.780** → 0.774 → 0.753 | **0**, 1, **0** | 50 s |

**Observation.** Training loss kept falling every epoch (e.g. LSTM 0.172 → 0.105) while validation recall
peaked after 1–4 epochs. Two causes are likely:
- **Objective mismatch.**
  - The loss works on raw Euclidean distance, but retrieval ranks by cosine (the angle).
  - The model can reduce its loss by changing vector *lengths*, which cosine ignores.
- **A small labelled set.** There are only 87k pairs, and the models overfit them quickly.

Every run finished far inside the 40-minute budget.

**Note on initialization.** The *untrained* RNN, LSTM and GRU already score about 0.69–0.72, close to BoW.
Their input is GloVe, and a random recurrent network roughly averages it. The Transformer starts much lower
(0.47) because its random input projection scrambles the GloVe vectors.

**Max pooling is the exception.** The untrained LSTM with max pooling scores 0.78–0.80, *above* BoW (0.752),
and training only lowers it: for seeds 42 and 44 the kept checkpoint is the untrained network (best epoch 0).
A max over 256 random nonlinear features of the word vectors already acts as a strong, order-light bag of
words, and this contrastive loss does not improve it. Its test score (0.797) is therefore reported, but not
counted as a learned improvement.

---

## 7. Evaluation protocol

**The idea.** Measure encoder quality with **exact** search, so no index approximation is mixed into the encoder comparison.

**Metric.** *Semantic Recall@10* is the fraction of a query's relevant questions found in its top 10, averaged over queries:

```
Recall@10(q) = |top10(q) ∩ relevant(q)| / |relevant(q)|
```
Example: a query with 3 relevant questions, 2 of them in the top 10, gives 2/3 ≈ 0.667. Recall@10 for a
model is the average of these values over the 1,000 test queries.

**How it is computed** (`src/evaluation/encoder_eval.py`):
- **Exact cosine search.**
  - Vectors are scaled to length 1, which makes the dot product equal the cosine.
  - FAISS `IndexFlatIP` then compares each query with every corpus vector.
  - Ties are broken by smaller ID, so results are identical on every run.
- Duplicate IDs in a result list are counted once.
- Queries with an empty relevance list are rejected.
- Before evaluating, the code checks that every target is present in the corpus being searched.

**Split discipline:**
- Model selection and early stopping use **validation** only.
- All reported encoder comparisons and experiments use **test**.
- Hyperparameters were fixed in advance and never changed after looking at test numbers.

**Aggregation.**
- Results are given as mean ± sample std (ddof = 1) over seeds 42/43/44.
- The std shows how much of a difference between encoders could be training luck.
- BoW is deterministic, so its std is 0.

**Latency.** We time what a user experiences: **one query at a time**, after warm-up.
- One FAISS thread, so results don't depend on the machine's core count.
- CUDA synchronization around encoding, so GPU work is actually finished when the clock stops.
- Split into encode / search / end-to-end.
- Reported as **p50** (the median) and **p95** (95 % of queries were at least this fast). The 50 ms goal is about the slow tail, hence p95.

---

## 8. Embedding export and integration with the search layer

**The idea.** Run each trained encoder once over the whole corpus and all queries, and save the vectors.
The search side then never needs the model.

**Export** (`src/export.py`, `python -m src.cli export`):
1. Encodes the corpus subset and all 2,000 queries with the best checkpoint.
2. Writes the arrays through `open_memmap` (straight to disk, without holding 500k × 256 floats in RAM) into a **staging** directory.
3. Spot-checks 32 random rows by re-encoding them; the maximum absolute error is about 4 × 10⁻⁷.
4. Scans for NaN, infinity and all-zero rows, which would break cosine.
5. **Publishes by atomic rename.** The staging folder becomes the real folder in one step, so a crash never leaves a half-written export that looks complete.
6. Refuses to overwrite an existing export unless `--replace` is given.

BoW seeds 43 and 44 are hardlinks of seed 42's arrays, because BoW is deterministic.

**Validation** (`python -m src.cli validate-export`) checks:
- the SHA-256 of every array against the metadata;
- shapes and dtypes;
- that there are no near-zero vectors;
- that the IDs match the subset and query files.

All 21 exports (7 variants × 3 seeds, 100k) pass. 500k exports exist for LSTM seeds 42, 43 and 44; they are used
for question 5 and the end-to-end latency.

**Integration gate.** Member 2's `load_artifacts` + `FlatIndex` on the real LSTM seed-42 export gives test
Recall@10 = **0.8220**, identical to Member 1's own evaluator. Two independent implementations agreeing to
4 decimals is strong evidence that the file contract is understood the same way on both sides.
- Member 2's E2 runner reproduces the same 0.8220 for exact cosine on the test split. Before the split fix, Member 2's `benchmark` command mixed both splits.
- It runs every index on the real exports.

**End-to-end system** (`src/end_to_end.py`, `python -m src.cli query`):
1. Loads the encoder and that encoder's exported corpus vectors.
2. Verifies that their `checkpoint_id`s match, and otherwise stops with `IncompatibleIndexError`.
3. Builds Member 2's configured index.
4. Answers typed questions, timing encode, search and the total.

---

## 9. Search layer (Member 2)

**The idea.** Given 500k vectors, find the 10 nearest to a query vector. Comparing against all of them
(*brute force*) is exact but slow at scale. *Approximate nearest-neighbour* (ANN) indexes inspect only a
small part of the corpus, chosen cleverly: much faster, but they can miss some true neighbours.

All indexes implement one protocol, `build(embeddings, ids)` and `search(queries, k) → (ids, scores)`, and
return **real question IDs**.
- FAISS internally numbers vectors 0, 1, 2…; the `IndexIDMap2` wrapper (Flat, HNSW) translates those numbers back to IDs.
- IVF stores the IDs natively.

| Index | Implementation | How it works | Default parameters | Knob |
|---|---|---|---|---|
| **Flat** | FAISS `IndexFlatIP` (cosine/dot) or `IndexFlatL2`, exact | compares the query with every vector | none | none (always exact) |
| **HNSW** | FAISS `IndexHNSWFlat` | builds a graph linking each vector to its nearest neighbours, in layers: sparse long-range links on top, all vectors at the bottom. Search walks greedily downhill towards the query. | M = 32, efConstruction = 200, efSearch = 64 | `efSearch`: candidates kept during the walk; higher is more accurate and slower; no rebuild needed |
| **IVF** | FAISS `IndexIVFFlat`, k-means coarse quantizer | k-means sorts the corpus into `nlist` clusters; a query scans only its `nprobe` nearest clusters (16/512 ≈ 3 % of the corpus) | nlist = 512, nprobe = 16 | `nprobe`: more clusters means more recall and slower search |
| **LSH** | From-scratch NumPy random-hyperplane LSH | random planes give each vector a bit pattern; vectors with matching patterns share a bucket; the query's buckets in all tables are collected and re-ranked exactly | 12 bits × 16 tables | more bits: smaller buckets, faster, less recall; more tables: more recall, more candidates |

**LSH in more detail** (`search/lsh.py`):
- A random plane through the origin gives each vector one bit: which side of the plane it lies on.
- Two vectors at angle θ get the same bit with probability **1 − θ/π**, so similar directions usually agree.
- With 12 planes per table, a bucket holds vectors whose 12 bits all match.
- With 16 independent tables, a true neighbour gets 16 chances to share a bucket with the query. The overall chance of becoming a candidate is `1 − (1 − p¹²)¹⁶`.
- Candidates are then **re-ranked exactly**, so LSH never returns a wrong order among the candidates it found; it can only miss neighbours outside them.
- **Weakness:** when an encoder's vectors all sit in a narrow cone (Transformer, RNN; §10.1), nearly all vectors share the same bits. LSH then re-ranks almost the whole corpus and becomes slower than brute force (question 7).

**Metrics:** cosine, dot or Euclidean, each optionally on unit-normalized vectors, all selected from YAML or
`--override` without code changes (`live-swap`).
- On unit vectors, ‖a − b‖² = 2 − 2·cos(a, b), so all three give the same ranking.
- On raw vectors, dot product favours long vectors regardless of meaning (question 2).

**Measurement** (`search/benchmark.py`):
- Single-query latency after 100 warm-up queries, 3 repetitions, FAISS pinned to 1 thread; reports mean, p50, p95 and p99.
- Build time.
- Index size.
- Peak memory, sampled every 5 ms during the build.
- ANN and semantic Recall@10.
- How many queries were evaluated and how many were excluded.

**Query splits.** Every search runner takes `--split` and defaults to the **test** split. The search
questions (2, 5, 6, 7) were measured on the test split with `experiments/search_questions.py`, using Member 2's
index classes. Member 2's own runners (`results/search/`) reproduce those numbers (see `results/README.md`).

**Post-review fixes.** These were applied after the code review:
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

---

## 10. Results

### 10.1 Encoder comparison (test, exact cosine, 100k corpus)

| Variant | Validation R@10 | **Test R@10** | Trainable params |
|---|---:|---:|---:|
| lstm | 0.7904 ± 0.0061 | **0.8117 ± 0.0096** | 571,392 |
| lstm_max † | 0.7863 ± 0.0104 | 0.7970 ± 0.0080 | 571,392 |
| gru | 0.7739 ± 0.0047 | 0.7928 ± 0.0051 | 428,544 |
| rnn | 0.7586 ± 0.0068 | 0.7798 ± 0.0063 | 142,848 |
| bow | 0.7523 | 0.7618 | 0 |
| transformer | 0.6160 ± 0.0032 | 0.6384 ± 0.0099 | 1,131,264 |
| lstm_last | 0.6057 ± 0.0086 | 0.6296 ± 0.0032 | 571,392 |

† Best checkpoint is the untrained network for seeds 42 and 44 (§6).

**Is the ranking real or noise?** (`python -m experiments.significance`, paired bootstrap over the 1,000
test queries, each query's recall averaged over the 3 seeds; `results/member1/significance/`)

| Comparison | Difference | 95 % CI | Significant? |
|---|---:|---|---|
| LSTM − GRU | +1.9 pts | [+0.4, +3.3] | **yes** (p = 0.010) |
| LSTM − LSTM-max | +1.5 pts | [−0.2, +3.1] | no (p = 0.08) |
| LSTM − RNN | +3.2 pts | [+1.4, +5.0] | **yes** (p < 0.001) |
| LSTM − BoW | +5.0 pts | [+2.7, +7.3] | **yes** (p < 0.001) |
| GRU − BoW | +3.1 pts | [+0.8, +5.5] | **yes** (p = 0.008) |
| GRU − RNN, RNN − BoW | +1.3, +1.8 pts | both include 0 | no |
| any recurrent/BoW − Transformer or LSTM-last | +12 to +18 pts | far from 0 | **yes** |

- Each variant's Recall@10 has a 95 % CI of about ±0.02 from query sampling alone.
- For any two of the top four encoders (LSTM, GRU, RNN, BoW), 62–71 % of queries get exactly the same recall; the ranking is decided by the remaining third.

**Reading the table:**
- The gated recurrent models are best. **The LSTM is significantly ahead of the GRU** (before contractions were split, the two were tied: p = 0.11); both beat BoW, and the LSTM also beats the RNN.
- The parameter-free GloVe average is a **strong baseline**: the trained RNN beats it by only 1.8 points.
- The Transformer, despite having the most parameters, is 17 points behind the LSTM.
- Last-state pooling costs the LSTM 18 points (question 4 explains why).
- Test scores are slightly higher than validation for every model. That's a property of the two query sets, not overfitting to test: test was never used for any decision.

**Why the Transformer is weak here.** Its vectors occupy a very narrow cone: two random corpus questions have
cosine **0.996** in its space, compared with 0.25 for the LSTM. When everything points almost the same way,
small differences must carry all the meaning.

| Encoder | Mean cosine between random corpus questions |
|---|---:|
| lstm | 0.245 |
| gru | 0.623 |
| lstm_last | 0.681 |
| bow | 0.771 |
| lstm_max | 0.825 |
| rnn | 0.982 |
| transformer | 0.996 |

The RNN is almost as collapsed yet still retrieves well, so cone collapse alone does not explain the gap.
A more likely cause is under-training: a 2-layer Transformer trained from scratch on 87k pairs for 1–2 epochs.
Attention models are known to need more data than recurrent ones.

### 10.2 Latency (LSTM seed 42, single query, exact Flat, 100k corpus, 200 test queries; measured before contractions were split, which does not affect timing)

| Device | Encode p50 / p95 | Search p50 / p95 | End-to-end p50 / p95 |
|---|---|---|---|
| CUDA (GTX 1660 Ti) | 2.02 / 3.62 ms | 6.00 / 8.66 ms | 8.26 / 11.57 ms |
| CPU | 1.35 / 2.11 ms | 6.60 / 9.18 ms | 7.99 / 11.06 ms |

- For a single short question, the CPU encodes faster than the GPU: launching GPU work and copying data back costs more than the tiny computation.
- End to end is far below the 50 ms target. For scaling to 500k and HNSW, see §10.2b and [`QUESTIONS.md` §5](QUESTIONS.md#q5).

### 10.2b Official target: end-to-end latency at 500k (CPU, 1 FAISS thread, 1,000 test queries)

Measured with `python -m src.cli query --benchmark 1000 --corpus-size 500000`. Each query is timed from raw
text to top-10 IDs: encoding with the LSTM (seed 42) on CPU, then search with Member 2's index.

| Index | Recall@10 | Encode p50 / p95 | Search p50 / p95 | **End-to-end p50 / p95** |
|---|---:|---|---|---|
| HNSW (M 32, efSearch 64) | 0.705 | 0.95 / 1.35 ms | 0.42 / 0.63 ms | **1.38 / 1.93 ms** |
| Flat (exact) | 0.725 | 1.48 / 2.05 ms | 32.6 / 38.7 ms | **34.2 / 40.5 ms** |

- Both meet the 50 ms goal at 500k.
- Brute force has about 10 ms of headroom at p95 on one core, and would miss the goal at around 600k questions.
- HNSW is about 25× faster for 2.0 points less recall.
- Raw outputs: `results/member1/end_to_end/`.

### 10.3 Experiments

The full answers, with method, tables and interpretation, are in [`QUESTIONS.md`](QUESTIONS.md). The short version:

| Question | Short answer |
|---|---|
| Q1 Word shuffle | BoW drops 0; RNN 2.0 pp; Transformer 6.3 pp; GRU 8.4 pp; LSTM 11.2 pp. The best models rely most on word order. |
| Q2 Metrics | On unit vectors, cosine, dot and Euclidean give the same top-10 lists. On raw vectors only cosine is unchanged; dot and Euclidean diverge depending on how much vector lengths vary. |
| Q3 Length | The Transformer is separated at every length. The LSTM separates from GRU and RNN at 9–16 tokens; past 16 tokens the gated models pull away from the RNN, and the GRU–LSTM order varies by seed. |
| Q4 Pooling | Mean pooling beats last state everywhere; the gap grows from 12 pp (short) to 35 pp (17+ tokens). Max pooling scores 0.797 but is mostly untrained (best epoch 0 for 2 of 3 seeds). |
| Q5 Scaling | Over 3 seeds, per 10× data: Flat search latency grows about 10× (28.3 ± 0.1 ms p50 at 500k). HNSW search latency grows about 1.6× (0.35 ms at 500k), but its build time grows about 36× (143 s) and it uses 26 % more memory. |
| Q6 Incompatible spaces | GRU queries on a Transformer index give Recall@10 = 0.000. Same dimension, no error, meaningless results. |
| Q7 Approximate index | Yes. LSTM wins under HNSW at every efSearch, and its lead grows to 12 pp at efSearch 8. Under IVF it stays about 2 pp ahead of the GRU. LSH flips the ranking only because it degenerates into brute force on clustered encoders (up to 99,999 of 100,000 candidates). |

Plots and CSVs: see [`results/README.md`](../results/README.md).
- `results/member1/e1_word_shuffle/`, `e3_length_buckets/`, `e4_pooling/`.
- Search-question CSVs in `results/member1/questions/`.
- Member 2's runners in `results/search/`.

---

## 11. Testing and verification

`pytest -q` runs **90 tests**:
- 45 for Member 1 and 45 for Member 2, including 16 regression tests for the post-review fixes.
- All pass on CPU in about 30 s, using a synthetic QQP fixture, so no real data is needed.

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

**Smoke pipeline** (`python -m src.cli smoke`): runs the whole system on synthetic data in a few minutes.
- Steps: prepare, train 6 variants × 2 seeds, export, validate, Member 2 Flat cross-check, E1/E3/E4.
- All outputs are labelled `source: synthetic`.

---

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
foreach ($s in 42, 43, 44) { & $py -m src.cli export --config configs/lstm.yaml --seed $s --corpus-size 500000 --device cuda --replace }
& $py -m experiments.search_questions --questions q2 q6 q7 --seeds 42 43 44
& $py -m experiments.search_questions --questions q5 --seeds 42 43 44
& $py -m src.cli query --config configs/lstm.yaml --seed 42 --corpus-size 500000 --benchmark 1000   # official end-to-end latency
& $py -m src.cli query --config configs/lstm.yaml --seed 42 --text "How do I learn Python?"          # live demo
```

Member 2's runners (E2/E5/E6/E7) are listed in [`search/README.md`](../search/README.md).

**Environment.**
- Python 3.11, torch 2.14.1+cu126, faiss-cpu 1.16.1, numpy 2.4.6.
- Windows 11, NVIDIA GTX 1660 Ti (6 GB), 32 GB RAM.
- Every run records its environment, git commit and source-file hashes in `run_meta.json`.

**Determinism.**
- Splits, queries and subsets are byte-identical across runs; their SHA-256 fingerprints are in the manifest.
- Training is seeded. GPU kernels may introduce small nondeterminism, which is one reason results are reported over 3 seeds.

---

## 13. Limitations, deviations and open items

1. **ID-reuse policy (`text_identity`).** A necessary deviation from the spec's fail-on-conflict default (§3.2). It needs sign-off.
2. **Pair-aware corpus fill.** Uses the spec's suggested option. It means the 100k corpus is train-heavy; held-out non-query questions appear only from about 430k onward (§3.3, step 5).
3. **Relevance = direct positive edges only.** QQP labels are incomplete, so some retrieved paraphrases are unlabelled true duplicates and count as misses. Absolute recall is therefore a lower bound.
4. **Short training.** Every model early-stopped within 4 epochs.
   - The contrastive loss on raw Euclidean distance does not match cosine retrieval.
   - A cosine-based loss or in-batch negatives would probably help, especially the Transformer.
   - The hyperparameters were frozen by the spec, so any such change must be a separate, labelled variant.
5. **500k exports cover the LSTM only** (3 seeds). The other variants were not exported at 500k, because Q5 concerns index scaling, not encoders.
6. **Member 2 review findings: resolved.** All items are fixed and covered by `search/tests/test_fixes.py`; see `search/README.md`.
7. **The 33+ token bucket is empty** in the test queries (the longest is 31 tokens), so long-question claims rest on 103 queries of 17–31 tokens.

---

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
  end_to_end.py encoder + Member 2 index: live query and end-to-end latency (`src.cli query`)
  smoke.py      synthetic end-to-end pipeline
  cli.py        prepare-data, prepare-vocab, train, evaluate, export, validate-export, experiment, query, smoke, info, run-all
experiments/    common.py, word_shuffle.py (E1), length_buckets.py (E3), pooling_comparison.py (E4),
                search_questions.py (Q2/Q5/Q6/Q7 on the test split)
search/         Member 2: flat.py, hnsw.py, ivf.py, lsh.py, metrics.py, loader.py, benchmark.py, experiments.py, README.md
tests/          Member 1 tests (+ search/tests for Member 2)
results/        small CSV/JSON/PNG summaries (README.md explains each folder)
docs/           PROJECT_REPORT.md (this file), IMPLEMENTATION_GUIDE.md, QUESTIONS.md, member1.md
```
