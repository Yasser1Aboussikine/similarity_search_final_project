# Implementation guide: how the code works

This guide explains the **code**: what each part does, why it was built that way, and where to look.
Results live in [`PROJECT_REPORT.md`](PROJECT_REPORT.md), and the seven project questions are answered in
[`QUESTIONS.md`](QUESTIONS.md).

**How to read it.** Every section follows the same pattern:
1. **The idea** in plain words.
2. **A concrete example**, with real data where possible.
3. **How the code does it**, with file and function names.
4. **Why it was done this way**, which is what an examiner will ask.

Read §1 and §2 first. Then go through §3–§9 with the named file open beside you.

---

## Contents
1. [The big picture](#1-the-big-picture)
2. [One question, end to end](#2-one-question-end-to-end)
3. [Data preparation](#3-data-preparation-srcdata)
   - [3.1 Cleaning](#31-cleaning-preprocesspy)
   - [3.2 The leakage-safe split](#32-the-leakage-safe-split-splitpy)
   - [3.3 Tokenizer and vocabulary](#33-tokenizer-and-vocabulary-tokenizerpy-glovepy)
4. [The encoders](#4-the-encoders-srcencoders)
5. [Training](#5-training-srctraining)
6. [Evaluation](#6-evaluation-srcevaluationencoder_evalpy)
7. [Export: the contract between the two halves](#7-export-the-contract-between-the-two-halves-srcexportpy)
8. [The search engine](#8-the-search-engine-search)
9. [The experiments](#9-the-experiments)
10. [Oral-exam questions](#10-oral-exam-questions)
11. [Shortest path through the code](#11-shortest-path-through-the-code)

---

## 1. The big picture

**The task:** given a new question, return the 10 most similar questions out of up to 500,000, in under 50 ms.

**The idea behind all of it: turn text into vectors.** A neural network (the *encoder*) turns each
question into a list of 256 numbers, a *vector*. It is trained so that questions with the same meaning get vectors pointing
in nearly the same direction. "Find similar questions" then becomes "find the nearest vectors", which
is a geometry problem that specialised libraries (FAISS) solve very fast.

```
"How do I learn Python?"  ──encoder──►  [0.12, -0.40, 0.03, ... 256 numbers]  ──index──►  10 nearest vectors  ──►  10 questions
```

The project has two halves. They talk to each other **only through files**:

```
            MEMBER 1  (src/, experiments/)                       MEMBER 2  (search/)
 ┌──────────────────────────────────────────────┐      ┌───────────────────────────────────┐
 │ Kaggle questions.csv                         │      │                                   │
 │   → clean → split → tokenize → GloVe vocab   │      │ loader.py: read + verify files    │
 │   → train encoder (Siamese, contrastive)     │      │ flat / hnsw / ivf / lsh indexes   │
 │   → encode corpus + queries ──────────────── │─────►│ benchmark.py, experiments.py      │
 │        artifacts/embeddings/<variant>/seed_s │files │ (recall, latency, memory, E2–E7)  │
 └──────────────────────────────────────────────┘      └───────────────────────────────────┘
                      ▲                                                   │
                      └──── src/end_to_end.py: typed text → encoder → index (live demo) ◄┘
```

**Why files instead of shared code?**
- Each member could work and test alone. Member 2 developed the search engine on fake ("mock") vectors before any model existed.
- `search/` never imports `src/`, so the search engine needs only NumPy and FAISS, not PyTorch.

**Vocabulary used everywhere:**

| Term | Meaning |
|---|---|
| **Query** | The question we search *with*. There are 1,000 validation and 1,000 test queries. |
| **Corpus** | The questions we search *in*: 10k, 100k or 500k of them. Queries are never in it. |
| **Target / relevant item** | A corpus question labelled by humans as a duplicate of the query, i.e. the right answer. |
| **Embedding** | The vector an encoder produces for one question. |
| **Variant** | One encoder design: `bow`, `rnn`, `lstm`, `gru`, `transformer` or `lstm_last`. |
| **Seed** | The random starting point of a training run. Each variant is trained 3 times (seeds 42, 43, 44) to measure noise. |

**Two kinds of recall:**

| Name | Question it answers | Compared against | What it measures |
|---|---|---|---|
| **Semantic Recall@10** | Of the true duplicates, what fraction is in the top 10? | `ground_truth.json` (human labels) | the **encoder** (plus any loss from the index) |
| **ANN Recall@10** | Did the fast, approximate index return the same top 10 as an exact search? | exact Flat search on the same vectors | the **index** only |

Example: if a query has 2 true duplicates and 1 of them is in the top 10, semantic recall = 1/2 = 0.5.
If HNSW returns 9 of the 10 items exact search returns, ANN recall = 0.9.

---

## 2. One question, end to end

You run:
```powershell
python -m src.cli query --config configs/lstm.yaml --seed 42 --text "How do I learn Python?"
```

| # | What happens | Code |
|---|---|---|
| 1 | The CLI reads `configs/lstm.yaml`. That file says `inherit: base.yaml`, so base values are loaded first and LSTM values override them | `src/cli.py: cmd_query`, `src/config.py: load_config` |
| 2 | The trained model is loaded from `checkpoints/lstm/seed_42/best.pt`. The frozen GloVe table comes from `data/processed/vocab/` | `src/encoders/inference.py: load_encoder` |
| 3 | The corpus vectors exported by *this same model* are loaded. Their `checkpoint_id` must equal the model's, otherwise the program stops (see §8.3) | `src/end_to_end.py: build_system`, `search/loader.py: load_artifacts` |
| 4 | An HNSW index is built over the corpus vectors, once at startup (about 20 s at 100k) | `search/factory.py: build_index_from_config`, `search/hnsw.py: build` |
| 5 | The text is lowercased and cut into tokens: `how` `do` `i` `learn` `python` `?` | `src/data/tokenizer.py: tokenize` |
| 6 | Each token becomes its number in the vocabulary. Unknown words become `<UNK>` (ID 1); anything beyond 64 tokens is dropped | `Tokenizer.encode` |
| 7 | Each number is looked up in GloVe, giving 6 vectors of 300 numbers. The LSTM reads them left to right, producing 6 *hidden states* of 256 numbers. Their **mean** is the sentence vector | `src/encoders/recurrent.py: forward`, `pooling.py: pool` |
| 8 | The vector is scaled to length 1 (because the metric is cosine), and HNSW finds the 10 nearest corpus vectors | `search/hnsw.py: search`, `search/metrics.py` |
| 9 | FAISS returns internal row numbers (0, 1, 2…); the `IndexIDMap2` wrapper turns them into real question IDs | `search/hnsw.py` |
| 10 | The IDs are looked up in `artifacts/corpus.csv` and printed with their scores and timings | `src/end_to_end.py: run_queries` |

Measured at 500k on CPU: encoding takes about 1.3 ms, search 0.5 ms, total about 1.9 ms. The goal is under 50 ms.

---

## 3. Data preparation (`src/data/`)

Commands: `python -m src.cli prepare-data`, then `python -m src.cli prepare-vocab`.

### 3.1 Cleaning (`preprocess.py`)

**The idea.** Each row of the Kaggle file is a *pair* of questions with a label:

| id | qid1 | qid2 | question1 | question2 | is_duplicate |
|---|---|---|---|---|---|
| 0 | 1 | 2 | What is the step by step guide to invest in share market in india? | What is the step by step guide to invest in share market? | 0 |

We turn this into two clean tables:
- `questions.csv`: one row per *distinct* question (`qid, text`);
- `pairs.csv`: one row per labelled pair (`qid1, qid2, is_duplicate`).

**How (`clean_qqp`):**
1. **Light text cleaning.**
   - What it does: Unicode NFC (so "é" is always the same character), trimming, and collapsing repeated spaces.
   - What it deliberately keeps: punctuation, numbers and words like "not". Removing them could change the meaning ("Is X safe?" vs "Is X not safe?").
   - What it never does: stemming or stop-word removal.
2. **One ID per distinct text.**
   - Two questions whose text is identical when lowercased are the same question.
   - All their IDs collapse onto the smallest one.
3. **The ID-reuse problem.**
   - The Kaggle file sometimes uses the *same* ID for *different* texts: 13,698 IDs are affected.
   - With `id_conflict_policy: text_identity` (`configs/base.yaml`), every distinct text keeps or gets its own ID. Conflicts are logged in `qid_conflicts.csv`.
   - The alternative `error` stops the program. This deviation from the spec needs team sign-off.
4. **Cleaning the pairs.**
   - Each pair is stored once as `(smaller ID, larger ID)`.
   - A question paired with itself is dropped.
   - A pair labelled both 1 and 0 is dropped and logged, never guessed.

**Result:** 537,178 distinct questions and 403,776 pairs, of which 148,776 are duplicates. A report is written to `cleaning_report.json`.

---

### 3.2 The leakage-safe split (`split.py`)

This is the most important correctness step in the project: if it is wrong, every result is wrong.

#### The problem: leakage

We want to measure whether the model finds paraphrases **it has never seen**. Suppose we split the pairs
randomly into 80 % train and 20 % test:

> Training contains the pair **A ≡ B**. The test asks "find the duplicates of A", and the answer is B.
> The model was trained to put A and B close together, so it answers from memory. The test score looks
> great and means nothing.

It can also be indirect. If training has **A ≡ B** and **B ≡ C**, the model pulls A, B and C together,
so testing "A → C" is also memorised. This is called *leakage*: information from the test set leaking into training.

#### Step 1: find groups of connected questions (`connected_components`)

Picture every question as a dot and every **duplicate** pair (label 1) as a line between two dots.
A *group* (a "connected component") is everything you can reach by following lines:

```
 A ── B ── C        D ── E        F        G
   group 1          group 2    group 3  group 4   (F and G have no duplicates)
```

- **Only duplicate lines count.** A "not duplicate" label doesn't tie two questions together.
- **How the code builds the groups: union-find.**
  - Every question starts as its own group, and each duplicate pair merges the two groups.
  - The group's ID is its smallest question ID.
  - This takes a fraction of a second for 537k questions.
- **Real numbers:**
  - 448,102 groups;
  - 387,722 questions are alone (no labelled duplicate);
  - 48,187 groups have 2 questions and 7,241 have 3;
  - the largest group has 108.
- **Safety check: no giant group (`max_group_fraction` = 5 %).**
  - **Why a giant group is a problem.** A group can never be split (that would be leakage), so it must go
    *whole* into one split. 5 % of 537,178 is about 26,900 questions, while validation and test hold about
    53,700 each. A group that big would make up half of whichever held-out split received it, so that split
    would mostly measure one cluster. Putting it in train instead would remove a large region of the data from evaluation.
  - **A giant group usually signals bad labels.** Duplicate chains drift: "lose weight" ≡ "lose weight fast" ≡
    "fastest way to get fit" ≡ "get fit at the gym" ≡ "build muscle at the gym"… Each link is plausible, but
    union-find follows all of them and can join thousands of unrelated questions into one "group".
  - **So the program stops** with an error instead of producing a skewed or leaky split silently. A human must look at the data first.
  - **In our data the check passed easily.** The largest group has 108 questions (0.02 %), about 250 times below the limit.

#### Step 2: put whole groups into train / validation / test (`assign_groups`)

1. The groups are shuffled with a fixed seed.
2. Each group in turn goes to the split that is **furthest below its target**. The targets are 80 / 10 / 10 % of the *questions*.
   - Example: train holds 79.9 % and test 9.8 %. Test is further below its target, so the next group goes to test.
3. Result: **80.0000 / 10.0000 / 10.0000 %**, i.e. 429,743 / 53,718 / 53,717 questions.

**Why this stops leakage:** a group is never cut in two, so **no duplicate line connects a training
question to a test question**, directly or indirectly. Pairs whose two questions end up in different
splits (86,519 of them, all "not duplicate") are simply not used for training.

#### Step 3: choose the queries (`select_queries`)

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

**More details:**
- **Only direct duplicates count.** If a question X were only connected to 536 through another question,
  it would not count as a correct answer even though it's probably a paraphrase.
  - Human labels are incomplete, so some "misses" are actually correct.
  - Our recall is therefore a **lower bound**: the true quality is at least this good.
- In total there are **3,660 targets**, 1.88 per query on average and 32 at most.

#### Step 4: build the corpus as one ordered list (nested 10k ⊂ 100k ⊂ 500k)

The corpus is what we search *in*. **Queries are never in it**: a query would trivially find itself at rank 1.

All corpus questions are placed into **one ordered list**:

```
position:  0 ........ 3,659 | 3,660 ..................................... ~430,000 | ....... 535,178
           all 3,660        | training questions, added pair by pair,              | remaining validation/test
           targets          | then the remaining training questions               | questions (not queries)
```

- **The 10k corpus is the first 10,000 IDs of the list, the 100k the first 100,000, and the 500k the first 500,000.**
- So every smaller corpus is inside every larger one, and **all answers are present at every size**: the targets come first.
- When the corpus grows, the only thing added is more *distractors*, i.e. more wrong answers competing for the 10 places.
- That's why the drop in recall from 10k to 500k (question 5) measures how well the *encoder* separates questions. It's not answers going missing.
- **"Pair-aware fill":** training questions are added *two at a time*, as pairs, so the 100k corpus contains complete labelled pairs to train on.
- 35,178 questions don't fit in the 500k and are unused.

#### Step 5: the training pairs

Training uses the labelled pairs where **both** questions are in the train split **and** in the 100k corpus.
That gives **87,339 pairs: 51,440 duplicates and 35,899 non-duplicates.** Training on the 100k development
corpus is the spec's choice; it also keeps training within the 40-minute budget.

**Note:** training questions do appear in the *corpus*, which is fine. What matters is that the queries
and their answers are validation/test questions, from groups the model never saw.

#### Step 6: automatic checks (`_run_checks`)

15 checks run before anything is written. If one fails, the program stops. All are `true` in
`artifacts/split_manifest.json`, under `"checks"`:

| Check | Meaning |
|---|---|
| `no_group_crosses_splits` | every group is entirely in one split (no leakage) |
| `no_heldout_ids_in_train_pairs` | no validation/test question is used in training |
| `queries_outside_index` | no query is in the corpus |
| `targets_in_smallest_subset` | every answer is in the 10k corpus, so also in 100k and 500k |
| `query_not_own_target` | a query is never its own answer |
| `nested_subsets` | 10k ⊂ 100k ⊂ 500k |
| `exact_query_counts` | exactly 1,000 + 1,000 queries |

The other checks cover unique IDs, valid pair references, exact subset sizes, and so on.

#### Why validation and test queries are separate

- **Validation queries are used during training.** After every epoch we measure recall on them to choose the best epoch and decide when to stop.
- That choice is a form of fitting, so a score used to make a decision is slightly optimistic.
- **Test queries are used only for the final numbers**, because no decision was ever made with them.
- Member 2's search runners also default to the test split for the same reason.

#### Why the randomness is organised this way

`np.random.SeedSequence(split_seed).spawn(6)` creates **6 independent random streams** from one seed (42), one per step:
1. groups;
2. validation queries;
3. test queries;
4. pair order;
5. rest of train;
6. rest of held-out.

Changing one step's randomness never changes another step. The same input file gives **byte-identical**
splits on every machine, and the SHA-256 fingerprints in `split_manifest.json` prove it.

**Files written:**
- `artifacts/`: `corpus.csv`, `queries.csv` (with a `split` column), `ground_truth.json`, `subsets/corpus_{10000,100000,500000}.npy`, `split_manifest.json`;
- `data/processed/`: `split_assignments.csv`, `train_pairs.csv`.

---

### 3.3 Tokenizer and vocabulary (`tokenizer.py`, `glove.py`)

**The idea.** A neural network can't read text; it reads numbers. So text → list of words → list of word numbers → list of word vectors.

**Tokenizing** (`tokenize`):
1. Normalize: NFC, collapse spaces, lowercase.
2. Turn the curly apostrophe ’ into a plain '.
3. Split contractions the way GloVe was trained: *don't* → `do` `n't`, *can't* → `ca` `n't`, *what's* → `what` `'s`, and likewise `'m` `'re` `'ve` `'ll` `'d`. GloVe has these pieces but not the whole words, so without this split every *don't* or *what's* became `<UNK>`. Other apostrophes stay inside the word (*o'neill*).
4. Everything else is a word, or a single punctuation mark.

```
"What's the best way to learn C++?"  →  what | 's | the | best | way | to | learn | c | + | + | ?
```

**Vocabulary and GloVe table** (`build_vocab_and_table`):
- **GloVe** is a public table that gives each English word a 300-number vector, learned from 6 billion words of text.
  Words with similar meanings have similar vectors ("car" is near "vehicle").
- The vocabulary contains **only words from training questions**, so the model never "sees" test words in advance.
  - The training questions contain 34,766 different words; 29,642 of them are in GloVe.
  - The other 5,124 (typos, rare names) all become `<UNK>` (unknown): about 2 % of all tokens.
- Final vocabulary: `<PAD>` (ID 0), `<UNK>` (ID 1), then 29,642 words ordered by frequency, **29,644 entries in total**.
- The table is 29,644 × 300 numbers.
  - `<PAD>` is all zeros.
  - `<UNK>` is a small fixed random vector.
- The table is **frozen** (never trained). This is a requirement of the spec, and it keeps the trainable model small.

**Truncation and padding:**
- Questions longer than 64 tokens keep their first 64 tokens (457 questions out of 537k).
- In a batch, shorter questions are padded on the *right* with `<PAD>` up to the longest question's length.
- A **mask** records which positions are real (True) and which are padding (False):

```
batch:   [ how  do  i   learn python ?   ]     mask: [T T T T T T]
         [ is   x   safe ?   <PAD> <PAD> ]           [T T T T F F]
```

**`TokenCache`.** All 537,178 questions are tokenized **once** and stored as one long array plus start offsets
(`token_cache.npz`), so training and evaluation never re-tokenize.

---

## 4. The encoders (`src/encoders/`)

**The idea.** An encoder turns the sequence of word vectors into **one** sentence vector. Each variant does it differently.

**Common interface** (`base.py: SentenceEncoder`):
```
forward(token_ids: batch × length (integers), valid_mask: batch × length (True/False))  →  batch × d  (sentence vectors)
```
- Every encoder starts with the frozen GloVe lookup: `nn.Embedding.from_pretrained(table, freeze=True)`.
- Output vectors are **raw** (not scaled to length 1). Scaling is the search side's decision.

### The variants

| Variant | How it builds the sentence vector | Output size | Trained numbers (parameters) |
|---|---|---:|---:|
| `bow` | **Average of the word vectors.** No learning at all. | 300 | 0 |
| `rnn` | Reads words left to right with a simple recurrent cell (tanh) and keeps a "memory" of 256 numbers, updated at each word. Sentence = average of the memories. | 256 | 142,848 |
| `lstm` | Same reading, with an **LSTM** cell: gates decide what to keep, forget and output, so it remembers longer. | 256 | 571,392 |
| `gru` | Same with a **GRU** cell: a lighter LSTM with 2 gates instead of 3. | 256 | 428,544 |
| `transformer` | Every word looks at **every other word at once** (self-attention). Position is added with sinusoidal codes. 2 layers, 4 heads. Sentence = average of the outputs. | 256 | 1,131,264 |
| `lstm_last` | The same LSTM, but the sentence vector is the **memory after the last real word** instead of the average. | 256 | 571,392 |

**Why the LSTM has 4× more parameters than the RNN:**
- The RNN has 1 set of weights.
- The LSTM has 4: input gate, forget gate, output gate, and the candidate memory.
- That's 4 × (300 + 256 + 1) × 256 + 4 × 256 = 571,392 parameters. The GRU has 3 sets.

### Packed sequences (`recurrent.py`)

- **The problem:** with right padding, an RNN would keep reading `<PAD>` tokens after the real words and change its memory.
- `pack_padded_sequence` tells PyTorch each sentence's true length, so the RNN **stops at the last real word**.
- Then `pad_packed_sequence` turns the result back into a rectangular batch.
- Without packing, `last` pooling would read the memory after the padding, and the same sentence would get different vectors depending on what it was batched with.
- A test checks exactly this: one sentence, padded in different ways, must give the same vector.

### Pooling (`pooling.py: pool`): turning one vector per word into one per sentence

Given hidden states `h` (batch × length × 256) and the mask:

| Mode | What it computes | How padding is ignored |
|---|---|---|
| `mean` | the average of the real words' states | padding states are set to 0, and the sum is divided by the true length, not the padded length |
| `last` | the state at position `length − 1`, the last real word | reads that position directly |
| `max` | for each of the 256 numbers, the largest value over the words | padding is set to −∞ first, so it can never be the max |

**Mean vs last** (question 4): `last` relies on the LSTM still remembering the beginning of the sentence
at its end, which gets harder for long questions. `mean` gives every word an equal voice.

### The Transformer (`transformer.py`)

1. GloVe 300 → linear layer → 256 numbers per word.
2. Add a **position code** (fixed sine/cosine waves) so the model knows word order.
3. 2 encoder layers. In each one:
   - every word computes attention weights over all words (4 "heads" look for different relations);
   - then a small feed-forward network (512, GELU) runs on each word.
4. The padding mask is passed as `src_key_padding_mask=~valid_mask`. PyTorch wants True = *ignore*, which is the opposite of our mask, hence `~`.
5. Mean pooling.

### BoW has no learned weights

The BoW vector is just the average of GloVe vectors, so all three seeds produce **the identical model**:
- the same `checkpoint_id`;
- exports stored as hardlinks to the same file.

That's why BoW's standard deviation across seeds is always 0.

### Other files
- `factory.py: build_encoder` reads `encoder.type` and `encoder.pooling` from the config and creates the right class.
- `inference.py: Encoder.encode(texts)` is the "use the model" adapter used after training:
  1. tokenize;
  2. sort by length, so similar-length sentences share a batch with less padding;
  3. pad and run the model without gradients;
  4. put the results back in the original order;
  5. return NumPy float32.

---

## 5. Training (`src/training/`)

### 5.1 The Siamese network (`siamese.py`)

**The idea:** show the model two questions and teach it "these mean the same" or "these don't".

```
question 1 ──► [ encoder ] ──► vector z1 ┐
                  (same weights)        ├──► distance D = ||z1 − z2|| ──► loss
question 2 ──► [ encoder ] ──► vector z2 ┘
```
- It is called **Siamese** because both questions go through the **same** encoder, with literally the same weights.
- This guarantees that every question is embedded the same way, into one shared space.
- Without that, comparing their vectors would make no sense, and search would be impossible.

### 5.2 The contrastive loss (`loss.py`)

```
D = ||z1 − z2||          (straight-line, Euclidean, distance between the two vectors)

loss = y · D²  +  (1 − y) · max(0, m − D)²          y = 1 duplicate, 0 not;  margin m = 1.0
```

| Pair | Loss | Effect |
|---|---|---|
| duplicate (y = 1) | D² | pulls the two vectors together; loss is 0 only when they coincide |
| not duplicate (y = 0), closer than 1.0 | (1 − D)² | pushes them apart |
| not duplicate, already farther than 1.0 | 0 | leaves them alone; they are "far enough" |

**Known weakness:**
- Training uses **straight-line distance on raw vectors**, but search uses **cosine (angle)**. The model can lower its loss by changing vector *lengths*, which cosine ignores.
- Some models ended up with all vectors in a narrow cone (report §10.1).
- A cosine-based loss is the main suggested improvement. The spec fixed this loss, so we didn't change it.

### 5.3 The training loop (`trainer.py: train_variant`)

```
epoch 0: measure validation recall of the untrained model (baseline)
repeat for epoch = 1 .. 10:
    for each batch of 128 training pairs (shuffled, seeded):
        z1, z2 = encoder(q1), encoder(q2)
        loss = contrastive_loss(z1, z2, labels)
        backpropagate; clip gradient norm to 1.0; AdamW step (lr 0.001, weight decay 0.0001)
    validation: encode the 1,000 validation queries + the 100k corpus, exact cosine search, Recall@10
    if recall improved  → save best.pt
    always              → save latest.pt (to resume after a crash)
    if no improvement for 2 epochs (patience) → stop
    if the 40-minute budget can't fit another epoch + validation → stop
```

- **Early stopping on validation recall**, not on the loss: we keep the epoch that is best *at the actual task*.
- In practice every model stopped within 4 epochs: the loss kept falling while validation recall stopped improving (report §10).
- **Checkpoints** store only the trainable weights, plus a **`checkpoint_id`** (SHA-256 fingerprint of the weights).
  - The frozen GloVe table is reloaded from `data/processed/vocab/` and verified by its fingerprint.
  - That keeps checkpoints small, and guarantees the same vocabulary is used.
- `run_meta.json` records the status (`complete`, `budget_limited`, …), the best epoch, the environment, the git commit and source hashes.
- BoW skips training (there is nothing to train) and only gets a validation score.

**Output:** `checkpoints/<variant>/seed_<s>/` containing `best.pt`, `latest.pt`, `run_meta.json`, `train_log.jsonl` and `resolved_config.yaml`.

---

## 6. Evaluation (`src/evaluation/encoder_eval.py`)

**The idea:** measure encoder quality with **exact** search, so that no index approximation is mixed in.

- **`exact_cosine_search`**:
  1. Scale every vector to length 1, so that the dot product equals the cosine.
  2. Use FAISS `IndexFlatIP`, which compares the query with every corpus vector.
  3. Fetch a few extra results and break ties by smaller ID (`np.lexsort`), so results are identical on every run.
  4. Refuse if a query is inside the corpus.
- **`semantic_recall_at_k`**: for each query, (targets found in the top 10) / (number of targets), then the average over queries.
- **`EvalData`** loads `queries.csv`, `ground_truth.json`, the subsets and the token cache. `corpus_ids(size)` double-checks that every target is in that corpus.
- **`measure_latency`** times single queries the way a user would send them:
  - after warmup, with 1 FAISS thread;
  - encode time, search time and end-to-end time are measured separately;
  - it reports mean, p50 and p95.
  - **p95** means 95 % of queries were at least this fast. The 50 ms goal is about these slow cases.

---

## 7. Export: the contract between the two halves (`src/export.py`)

**The idea:** run the trained encoder once over the whole corpus and all queries, and save the vectors, so Member 2 never needs the model.

`python -m src.cli export --config configs/lstm.yaml --seed 42 --corpus-size 100000` writes:

```
artifacts/embeddings/<variant>/seed_<s>/
  corpus_embeddings.npy   float32 (N, d)   one row per corpus question, raw (not normalized)
  corpus_ids.npy          int64 (N,)       the question ID of each row, same order
  query_embeddings.npy    float32 (2000, d)
  query_ids.npy           int64 (2000,)
  metadata.json           encoder, seed, dimension, checkpoint_id, normalized=false, source, SHA-256 of each array
```

**Safety mechanisms:**
- **All-or-nothing writes:**
  - Files are first written to a temporary staging folder.
  - The folder is then renamed into place in one step (`_publish`).
  - A crash halfway never leaves a half-written export that looks complete.
- **`check_matrix`** scans for NaN, infinity and all-zero rows, which would break cosine.
- **No accidental overwrites:** an existing export is only replaced with `--replace`.
- **`validate_export`** (`python -m src.cli validate-export`) re-computes every SHA-256 and checks the IDs against the subset files.
- **Raw vectors on purpose:** scaling to length 1 is a search choice. Keeping raw vectors lets question 2 show what happens with each metric on raw vs normalized vectors.

---

## 8. The search engine (`search/`)

### 8.1 One interface, four indexes (`base.py: SearchIndex`)

```python
index.build(embeddings, ids)          # embeddings: (N, d) floats, ids: (N,) question IDs
ids, scores = index.search(queries, k=10)   # each (Q, 10); best first
```

Every index returns **real question IDs**, not row numbers:
- FAISS internally numbers vectors 0, 1, 2…, and `faiss.IndexIDMap2` (used by Flat and HNSW) translates those numbers back to question IDs.
- IVF stores the IDs itself.
- If the translation were missing, everything would still run but return wrong questions.
- The mock data uses IDs 1000, 1002, 1004… specifically so that this mistake fails loudly.

#### Flat (`flat.py`): exact brute force
- **Idea:** compare the query with **every** corpus vector and keep the best 10.
- **Cost:** N comparisons per query, so time grows linearly. At 500k it takes about 30 ms per query on one core.
- **Why keep it:** it is the reference that defines the "correct" top 10 for ANN recall. It also includes a cache of exact results, so the reference isn't recomputed for every experiment.

#### HNSW (`hnsw.py`): a navigable graph
- **Idea:** connect each vector to its `M` nearest neighbours, forming a graph, and walk it greedily towards the query.
  It has **layers**, like a road map:
  - the top layer has few nodes and long links, like motorways;
  - the bottom layer has every node and short links, like local streets.
  Search starts at the top, moves greedily to whichever neighbour is closer to the query, then drops down a layer and repeats.
- **Knobs:**
  - `M` (32): links per node. More links give better recall but use more memory.
  - `efConstruction` (200): how carefully the graph is built. Higher builds a better graph, but builds more slowly.
  - `efSearch` (64): how many candidates the bottom-layer walk keeps. Higher is more accurate and slower. It can be changed **without rebuilding**, so the E7 sweep is cheap.
  - The code always uses `efSearch ≥ k`, since a list of 64 can't return 100 results.
- **Cost:** about 0.5 ms per query at 500k, and nearly flat as N grows. The price is building (about 160 s at 500k) and 26 % extra memory for the links.

#### IVF (`ivf.py`): clusters
- **Idea:** like a library sorted by topic.
  1. **Train:** k-means finds `nlist` = 512 cluster centres.
  2. **Build:** every vector is filed under its nearest centre.
  3. **Search:** find the `nprobe` = 16 centres nearest to the query, and compare exactly only against the vectors filed under them. That's 16/512 ≈ 3 % of the corpus.
- **Weakness:** a true neighbour filed under a centre we didn't visit is missed. A higher `nprobe` visits more cells, giving more recall and slower search.

#### LSH (`lsh.py`): random hyperplanes, written from scratch in NumPy
- **Idea:** cut space with random flat planes through the origin. Each plane gives a vector one bit: 1 if it is on the positive side, 0 otherwise.
  - Two vectors pointing in similar directions usually land on the same side of most planes, so they get the same bits.
  - Vectors with the same bits are put in the same **bucket**.
- **The numbers:** two vectors at angle θ get the same bit from one random plane with probability **1 − θ/π**.
  - Same direction: θ = 0, probability 1.
  - Opposite: θ = π, probability 0.
- **How the code does it:**
  1. Draw `n_tables` × `n_bits` = 16 × 12 random Gaussian planes, seeded with the embedding seed.
  2. **Build:** for each table, compute each vector's 12 bits as `sign(vector · plane)`. Pack the bits into one integer key (`bits · [1, 2, 4, …]`) and put the row in that bucket.
  3. **Search:** compute the query's 12-bit key in each of the 16 tables and collect every vector in those 16 buckets. These are the *candidates*.
  4. **Re-rank** the candidates **exactly** with the true metric and keep the top 10.
- **The two knobs pull in opposite directions:**
  - **more bits** means each bucket is more selective (all 12 bits must match), so there are fewer candidates. Search is faster but more true neighbours are missed.
  - **more tables** means more independent chances to share a bucket with a true neighbour. Recall is higher, at the cost of more candidates.
  - Together: the probability of becoming a candidate is `1 − (1 − p^bits)^tables`.
- **Weakness seen in question 7:**
  - When an encoder puts all vectors in a narrow cone (the Transformer, the RNN), nearly every vector gets the same bits.
  - So nearly everything becomes a candidate, and LSH re-ranks almost the whole corpus plus the hashing overhead. It ends up **slower than brute force**.
  - `last_avg_candidates` (in the benchmark CSV) shows how many candidates were re-ranked on average.

### 8.2 Metrics (`metrics.py`)

| Metric | Formula | Higher or lower is better? |
|---|---|---|
| `cosine` | a·b / (‖a‖‖b‖): the angle only | higher |
| `dot` | a·b: angle **and** length | higher; long vectors win regardless of meaning |
| `euclidean` | ‖a − b‖², straight-line distance | lower |

- `normalize: true` scales every vector to length 1 before searching.
- **Key fact (question 2):** on length-1 vectors, ‖a − b‖² = 2 − 2·cos(a, b), so all three metrics give **the same ranking**.
- On raw vectors they differ. Raw dot product failed badly (recall 0.00–0.11 depending on the encoder) because it favours long vectors.
- `exact_score_matrix` is a plain NumPy reference used by the tests to check FAISS.

### 8.3 Loading the files (`loader.py: load_artifacts`)

1. Find the folder from the config: `encoder.type` + `encoder.pooling` gives `lstm`, or `lstm_last` for last pooling.
2. Slice the corpus to the requested size using `subsets/corpus_<N>.npy`. For real data a missing file is an error; the loader doesn't silently take the first N rows.
3. Keep only the requested query split. The default is **test**; validation is for tuning.
4. Check `metadata.json` against the arrays: dimension, seed, `normalized=false`, and the required keys.
5. Return an `ArtifactBundle` with corpus vectors and IDs, query vectors and IDs, ground truth and metadata.

**Mixing vector spaces (question 6).** Vectors from two different models live in different "coordinate
systems", even when both have 256 numbers.
- Searching a Transformer corpus with GRU queries doesn't crash. It returns confident nonsense, with recall exactly 0.
- The loader's *provenance guard* compares the `checkpoint_id`s and refuses such a mix unless explicitly allowed.
- `src/end_to_end.py` refuses too, with `IncompatibleIndexError`.

### 8.4 Configuration (`factory.py`)

- `load_config` reads YAML and follows `inherit: base.yaml`.
- `--override search.index=ivf` changes any key from the command line.
- `build_index_from_config` turns `search.index` into the right class. That is why the **live swap** demo works with no code change.
- `config_for_seed` gives LSH (random planes) and IVF (k-means start) the same seed as the embeddings they index, so each seed's run is fully reproducible.

### 8.5 Measuring (`benchmark.py`, `evaluation.py`)

- **`measure_query_latency`**:
  1. Send 100 warmup queries, so that caches and threads are ready.
  2. Time each of the 1,000 queries **one at a time**, as users would send them, 3 times over.
  3. FAISS is pinned to 1 thread, so the result doesn't depend on how many cores the machine has.
  4. Report mean, p50, p95 and p99.
- **`PeakRssSampler`** checks the process's memory every 5 ms while the index builds, to catch the true peak.
- **`benchmark_bundle`**: build, time, compute ANN and semantic recall, and write one CSV row.
  - The row also records how many queries were evaluated and how many were excluded (those with no target in the corpus).
- **`evaluation.py`**:
  - `ann_recall_at_k` and `semantic_recall_at_k`;
  - `summarize_seed_values`: mean ± standard deviation over seeds. With 1 seed the std is undefined (NaN), not 0.

### 8.6 Member 2's experiment runners (`search/experiments.py`)

| Command | Question | What it does |
|---|---|---|
| `e2` | Q2 metrics | exact search with cosine, dot and Euclidean, on raw and on normalized vectors; compares the top-10 lists |
| `e5` | Q5 scaling | Flat vs HNSW at 10k / 100k / 500k: build time, memory, latency, recall |
| `e6` | Q6 mixed spaces | a Transformer corpus searched with GRU queries |
| `e7` | Q7 trade-offs | sweeps LSH bits/tables, IVF `nprobe` and HNSW `efSearch` for each encoder, and plots recall against latency |
| `live-swap` | demo | top 10 for a few queries with any index or metric chosen by `--override` |

---

## 9. The experiments

### Member 1 (`experiments/`)

All of them use `common.py: Evaluator`, which loads a checkpoint, encodes, and runs an exact search.

| File | Question | How |
|---|---|---|
| `word_shuffle.py` | Q1: does word order matter? | Each query's words are shuffled with a fixed per-query permutation (`shuffle_permutation`, seeded by the query ID), and recall is re-measured. BoW can't change, since an average ignores order. That makes it a built-in sanity check. |
| `length_buckets.py` | Q3: short vs long questions | Queries are grouped by token count (`bucket_of`: ≤8, 9–16, 17–32, 33+) and recall is compared per group. |
| `pooling_comparison.py` | Q4: LSTM `mean` vs `last` | The same LSTM architecture is trained with both pooling modes and compared, also per length group. |
| `search_questions.py` | Q2, Q5, Q6, Q7 | Search measurements on the test split, using Member 2's index classes. |

---

## 10. Oral-exam questions

1. **Why split by groups instead of by pairs?**
   - Duplicates are transitive: A ≡ B and B ≡ C means A ≈ C.
   - A random pair split would put paraphrases of test questions into training, and the model would answer from memory.
2. **Why is the query never in the corpus?** It would always find itself at rank 1, which is a meaningless perfect score.
3. **Why are the smaller corpora prefixes of the larger ones?** So all answers exist at every size, and growing the corpus only adds distractors. Recall changes then measure the encoder, not missing answers.
4. **Why separate validation and test queries?** Validation is used to choose the epoch, which biases it slightly upward. Test is never used for a decision.
5. **Why freeze GloVe?**
   - The spec requires it.
   - It keeps the trainable part small, so training is fast and stable on 87k pairs.
   - The variants then differ only in how they combine words.
6. **Why packed sequences?** So padding never changes the output, especially for `last` pooling.
7. **Why a Siamese network with shared weights?** Both questions must be embedded the same way, or distances between them mean nothing.
8. **Why does the contrastive loss have a margin?** Without it, the model could push all non-duplicates infinitely far apart. With it, pairs that are "far enough" (more than 1.0) stop contributing.
9. **Why export raw vectors?** Normalization is a search decision. Raw vectors let us show that raw dot product fails (question 2).
10. **Why do cosine, dot and Euclidean agree on normalized vectors?** ‖a − b‖² = 2 − 2·cos for vectors of length 1, so all three sort the same way.
11. **Why `IndexIDMap2`?** FAISS returns row numbers; users need question IDs.
12. **Why does HNSW lose a little recall as N grows?** The walk is greedy, so with more nodes it more often stops at a "local best". A larger `efSearch` explores more.
13. **When is LSH slower than brute force?** When the embeddings sit in a narrow cone, almost all vectors share buckets. LSH then re-ranks almost everything, plus the hashing cost.
14. **What happens with a corpus from one model and queries from another?** Nothing crashes, but recall is 0 with confident-looking scores (question 6). That's why the code checks `checkpoint_id`.
15. **Why p95 rather than the average?** Users notice the slow queries, so the 50 ms goal is about the tail.
16. **Why 3 seeds?** To tell real differences between encoders apart from training luck. We report mean ± std.

---

## 11. Shortest path through the code

1. `configs/base.yaml`: every setting, with comments.
2. `src/data/split.py`: read the docstring, then `select_queries` (25 lines) and `_run_checks`.
3. `src/encoders/recurrent.py` + `pooling.py`: the core model (60 + 30 lines).
4. `src/training/loss.py` + `siamese.py`: the training objective (20 + 25 lines).
5. `search/base.py` (`SearchIndex`) + `search/hnsw.py`: the search contract and the default index.
6. `search/lsh.py`: the from-scratch algorithm; it's worth knowing well.
7. `src/end_to_end.py`: everything connected in 150 lines.

**Try it yourself:**
```powershell
$py = ".venv\Scripts\python.exe"
& $py -m src.cli query --config configs/lstm.yaml --seed 42 --text "How can I improve my English?"
& $py -m src.cli query --config configs/bow.yaml  --seed 42 --text "How can I improve my English?"   # compare encoders
& $py -m search.experiments live-swap --config configs/lstm.yaml --override search.index=lsh
& $py -c "import json; m=json.load(open('artifacts/split_manifest.json')); print(m['counts']); print(m['checks'])"
& $py -m pytest -q search/tests/test_indexes.py -v      # see what the tests guarantee
```
