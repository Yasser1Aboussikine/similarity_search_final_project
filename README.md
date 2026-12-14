# Member 1 — AI Agent Implementation Specification

**Project:** Big Data Analytics — Project 1: Semantic Search Engine  
**Audience:** Coding agent (Codex, Claude Code, Cursor or equivalent) and Member 1  
**Purpose:** Implement, test and document the complete representation-learning side of the shared semantic search project. This is an implementation brief, not a completed codebase or a report of measured results.

---

## 0. Instructions to the coding agent

Act as a software/ML engineer working in the existing shared repository. Implement the requirements below as runnable Python code, not merely examples, notebooks, pseudocode or a proposed architecture. Inspect the repository and existing Member 2 interfaces first. Preserve existing working code and do not overwrite another member's files. Use the paths in this document for new modules where no equivalent already exists; adapt to an established repository layout without breaking the frozen data and API contract. Record any adaptations in the README.

### Operating rules

1. Read this entire document, then inspect the repository, available data, dependencies, GPU, disk and existing shared config. Produce a short implementation plan in the repository (e.g. `docs/member1_progress.md`) and update it as milestones pass.
2. Start with data preparation, a deterministic baseline and tests. Do not start long GPU training until the data, masking, loss and exact retrieval evaluator are validated.
3. Make small, testable changes. Run unit tests after each phase and an end-to-end smoke test before any real run. A smoke test must be cheap enough to run on CPU.
4. Implement all five encoder families through a single factory and one shared neural training loop. Do not copy the training pipeline five times. A one-line config change must switch the encoder or a supported pooling strategy.
5. Use real QQP labels for final experiments. Never create fabricated quality numbers, pretend training was performed, or present synthetic smoke results as real results.
6. Respect the one-GPU limit and the time budget; checkpoint and log actual execution time. Do not automatically launch all full training runs if the environment is not provisioned. Provide reproducible commands and clearly identify unexecuted steps.
7. Do not install unrelated frameworks, introduce BERT pretraining, build a web backend, or implement Member 2's ANN algorithms. Do not upload credentials, data, checkpoints or large arrays to Git. Do not make remote changes without authorization.
8. If a required input is unavailable, implement and test everything possible with small fixtures; report the exact missing file/device and the command needed to continue. Do not silently replace QQP, GloVe, split sizes or the experiment protocol.
9. At the end, return a summary of files changed, commands actually run, tests and results, remaining blockers, assumptions, and next commands. Keep measured outcomes distinct from expectations.

### Priority of requirements

- **Official:** the eight-page `Project 1 Semantic search engine (1).pdf` governs the assignment.
- **Frozen team contract:** `Member_2_Similarity_Search.md` governs shared artifacts, IDs, search interfaces and shared configuration. Do not create a competing split or file layout.
- **Selected engineering defaults:** this document specifies the implementation choices for Member 1. They are not extra instructor requirements. Where earlier Member 1 drafts differ, the explicit values here supersede those drafts, subject to compatibility with Member 2.

## 1. Scope, official requirements and ownership

The team is building a configurable top-10 semantic question retrieval engine over approximately 500,000 QQP questions. Its best full-scale configuration must answer in less than 50 ms. The assignment requires one-component-at-a-time experiments, identical data/splits/budget, and mean ± standard deviation across three seeds. Develop on 100k questions, scale to 500k, use one GPU, and respect the maximum two GPU-hours per variant.

Member 1 owns shared data preparation (review split and relevance rules with Member 2), text preprocessing, pretrained word vectors, five sentence encoders, pooling, Siamese training, exact semantic retrieval evaluation, E1/E3/E4, export and inference. Member 2 owns distance metric experiments, vector normalization for indexing, Flat/LSH/IVF/HNSW search, ANN fidelity, index benchmarks and E2/E5/E6/E7. Member 1 may use FAISS Flat locally, not as a competing production search implementation.

| Required encoder | Approach | Sentence dimension | Training |
|---|---|---:|---|
| Bag of word vectors (`bow`) | Mean of frozen GloVe vectors | 300 | None |
| Vanilla RNN (`rnn`) | One unidirectional tanh RNN | 256 | Siamese contrastive |
| LSTM (`lstm`) | One unidirectional LSTM | 256 | Siamese contrastive |
| GRU (`gru`) | One unidirectional GRU | 256 | Siamese contrastive |
| Transformer (`transformer`) | Two encoder-only self-attention layers | 256 | Siamese contrastive |

Support last valid state, masked mean and masked max for neural encoders. Mean is the default. The mandatory LSTM pooling experiment compares separately trained last-state and mean variants; max pooling must be supported but does not need an additional full training run unless requested. The BoW baseline specifically averages word vectors and is not a recurrent encoder.

**No BERT, Sentence-BERT, DistilBERT or decoder:** use a lightweight, randomly initialized encoder-only Transformer with the same frozen GloVe inputs as the recurrent models. This is the team's fairness decision, not a prohibition in the assignment.

```mermaid
flowchart TD
    A[QQP raw labeled pairs] --> B[Canonical questions and pair edges]
    B --> C[Group splits and nested corpus manifests]
    C --> D[Train-only vocabulary and GloVe table]
    D --> E[Encoder factory]
    E --> F[BoW baseline]
    E --> G[RNN / LSTM / GRU / Transformer]
    G --> H[Shared Siamese training]
    H --> I[Best validation checkpoint]
    F --> J[Exact cosine evaluator]
    I --> J
    J --> K[Encoder experiments E1 E3 E4]
    F --> L[Raw corpus and query export]
    I --> L
    L --> M[Member 2 search pipeline]
```

## 2. Technology and environment

| Tool | Purpose |
|---|---|
| Python 3.11 | Runtime |
| PyTorch | Models, loss, data loaders, training and inference |
| NumPy | Array manipulation, deterministic sampling and export |
| Pandas | QQP cleaning and tables |
| NetworkX or union-find | Positive connected components (choose union-find if memory is tight) |
| GloVe 6B 300d | Frozen input word embeddings |
| FAISS CPU | Exact cosine retrieval via `IndexFlatIP` |
| PyYAML | Shared configuration |
| Matplotlib | Plots |
| TensorBoard, tqdm | Optional logging and progress |
| Pytest | Tests |
| Colab/Kaggle or local CUDA | GPU execution |

Use an isolated environment. Example setup (select the PyTorch wheel compatible with the actual CUDA runtime; do not blindly replace an existing GPU-enabled PyTorch installation):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch numpy pandas networkx faiss-cpu pyyaml matplotlib tensorboard tqdm pytest
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
python -c 'import faiss; print(faiss.__version__)'
```

Provide `requirements.txt` or `pyproject.toml` and record the versions that were actually tested. Record Python, PyTorch/CUDA, FAISS, NumPy, GPU model, CPU threads and OS in run metadata. Use `python -m ...` invocation consistently, and `pathlib` for paths. Avoid platform-specific paths in committed configs.

Data inputs (user downloads or mounts them in an authorized environment):

- QQP: https://www.kaggle.com/datasets/quora/question-pairs-dataset — original labeled `questions.csv` with `qid1`, `qid2` and `is_duplicate`, not a reduced GLUE mirror without stable IDs. Validate the schema, do not assume the filename is correct solely because it exists.
- GloVe: https://nlp.stanford.edu/projects/glove/ — legacy `glove.6B.zip`, extract `glove.6B.300d.txt`. Record the exact release and input SHA-256. Do not download new embeddings for each run.

Suggested local paths: `data/raw/questions.csv`, `data/raw/glove.6B.300d.txt`. Keep them ignored by Git. All final commands must accept explicit paths or config overrides. Check storage before exports: 512 MB per neural 500k corpus matrix, 600 MB for BoW. Four neural encoders × three seeds plus deterministic BoW = 6.744 GB; full LSTM-last export adds 1.536 GB if all seeds are exported at 500k. Copies, indexes, checkpoints and intermediate files require more space. Use memory-mapped `.npy` files and avoid full matrix copies during export.

## 3. Repository and module contracts

Suggested layout (reuse equivalent existing modules):

```text
semantic-search/
├── configs/
│   ├── base.yaml
│   ├── bow.yaml
│   ├── rnn.yaml
│   ├── lstm.yaml
│   ├── lstm_last.yaml
│   ├── gru.yaml
│   └── transformer.yaml
├── src/
│   ├── data/
│   │   ├── preprocess.py      # canonical questions and edges
│   │   ├── split.py           # fixed split and nested manifests
│   │   ├── tokenizer.py       # deterministic tokenization + vocab
│   │   ├── glove.py           # frozen table preparation
│   │   └── dataset.py         # pairs, text batches, collator
│   ├── encoders/
│   │   ├── base.py            # inference and tensor contract
│   │   ├── factory.py
│   │   ├── bow.py
│   │   ├── recurrent.py       # shared logic for RNN/LSTM/GRU
│   │   ├── transformer.py
│   │   └── pooling.py
│   ├── training/
│   │   ├── siamese.py
│   │   ├── loss.py
│   │   └── trainer.py
│   ├── evaluation/
│   │   └── encoder_eval.py    # local exact semantic evaluator
│   ├── export.py
│   ├── config.py
│   └── cli.py
├── experiments/
│   ├── word_shuffle.py
│   ├── length_buckets.py
│   └── pooling_comparison.py
├── tests/
├── data/raw/                 # ignored
├── data/processed/           # generated
├── artifacts/                # shared, generated
├── checkpoints/              # generated
├── results/member1/          # metrics, plots, run metadata
├── requirements.txt
├── .gitignore
└── README.md
```

Public APIs (implement, do not leave as ellipses):

```python
class SentenceEncoder(torch.nn.Module):
    def forward(self, token_ids: torch.Tensor,
                valid_mask: torch.Tensor) -> torch.Tensor: ...

class Encoder:
    def encode(self, texts: list[str]) -> np.ndarray: ...
```

The first interface is differentiable and used in training. The second is a loadable inference adapter owning a model, tokenizer, device and batch size. `encode()` returns raw contiguous float32 embeddings in the original text order, including an empty array of shape `(0, d)` for an empty list. Reject a non-string or blank ad hoc question clearly. Run inference in eval mode with `torch.inference_mode()`. If inference is called during training validation, restore the previous train/eval state afterward.

`build_encoder(config, embedding_table)` returns one `SentenceEncoder`; `load_encoder(checkpoint_path, device, batch_size)` returns the inference adapter. For BoW, a lightweight saved manifest/table/vocabulary may act as a checkpoint. Use one factory, one tokenizer and one collator. Use explicit `ValueError` for unsupported options. The search module must not depend on the training module.

## 4. Data preparation and leakage-safe splits

### 4.1 Parse, clean and canonicalize QQP

Input schema:

| Field | Meaning |
|---|---|
| `id` | Pair ID |
| `qid1`, `qid2` | Original question IDs |
| `question1`, `question2` | Question text |
| `is_duplicate` | 1 duplicate, 0 nonduplicate |

Read IDs as integers, labels as binary values and text as strings. Drop invalid rows with missing IDs/text/labels and whitespace-only text; log counts. Normalize Unicode NFC, trim and collapse whitespace; preserve punctuation, numbers, negation and meaning. Keep cleaned display text, then use a deterministic lowercase canonical text key matching the tokenizer's case policy. Do not stem or remove stopwords.

Extract unique questions from both columns. One ID should map to one cleaned text. If conflicting texts for an ID differ after canonicalization, fail with an audit or apply a documented deterministic resolution agreed with the team. Canonicalize duplicate text across IDs by keeping the smallest original ID, retain `original_qid,canonical_qid` mapping, and remap both pair endpoints. Sort canonical questions by `qid`. Unordered edges use `(min(qid1,qid2), max(qid1,qid2))`. Drop self-pairs (audit negative self-pairs), repeated identical labeled pairs and conflicting labels on the same canonical edge (audit, do not choose a label silently). Record negative edges within positive components as potential label noise; keep directly labeled negatives under the default policy, unless an explicit documented filtering policy is applied to all variants.

Outputs:

```text
data/processed/questions.csv          # qid,text; all canonical questions
data/processed/pairs.csv             # qid1,qid2,is_duplicate
data/processed/qid_mapping.csv       # original_qid,canonical_qid
data/processed/cleaning_report.json  # counts, conflicts, source fingerprint
```

No pair may reference a missing canonical ID. Log raw/cleaned pair counts, distinct IDs, exact-text merges, positive/negative counts, missing records and final corpus feasibility. Do not assert that canonical cleaning always leaves at least 502k usable questions; check it.

### 4.2 Separate supervised partitions from search corpus

Positive duplicate relationships form a graph. Compute connected components over **all** canonical questions (include singleton nodes); union only positive edges. Assign entire groups to supervised train/validation/test partitions with split seed 42. Use a deterministic seeded group shuffle and target approximately 80/10/10 by question count, accounting for group sizes. Sort input IDs/groups before seeded operations; do not rely on hash/dict iteration order. Record realized ratios and largest groups. If a huge component or scarce positives prevents the required split, report it rather than splitting a positive component silently.

Supervised train pairs have both endpoints in the train group partition. No held-out texts or labels may enter the training batches or the vocabulary fit. Cross-partition pair edges are excluded from training. The validation and test groups are disjoint. Direct positive edges are relevance labels; connected components prevent leakage but **do not imply all transitive pairs are judged relevant**.

A retrieval collection is different from a supervised partition. It may contain training questions, held-out target questions and distractors. Only their frozen inference embeddings are indexed. That does not authorize training on held-out groups.

```mermaid
flowchart LR
    A[Positive duplicate graph] --> B[Connected components]
    B --> C[Train groups]
    B --> D[Validation groups]
    B --> E[Test groups]
    C --> F[Supervised pair examples]
    D --> G[1000 validation queries]
    E --> H[1000 test queries]
    D --> I[Held-out positive target IDs]
    E --> I
    I --> J[Indexed corpus]
    C --> J
    G -. outside index .-> J
    H -. outside index .-> J
```

### 4.3 Fixed queries, ground truth and nested subsets

Use exactly 1,000 validation and 1,000 test queries for the full protocol, if feasible. Each must have at least one directly labeled positive neighbor. The following deterministic selection policy is a proposed implementation of the team agreement:

1. For each held-out split separately, create adjacency from direct positive edges. Sort eligible IDs, then seeded shuffle using independent child RNG streams derived from split seed 42.
2. Traverse the candidate order. Select a candidate as a query only if it is not already reserved as a target of a selected query and none of its direct positive neighbors has already been selected as a query. Reserve all direct positive neighbors as targets when selecting it. Stop at 1,000 per split. This conservative selection keeps every known direct positive of every selected query out of the query set and available for indexing.
3. Merge validation/test queries and the reserved target IDs; assert the sets are disjoint. Build `ground_truth.json` using every selected query's sorted, unique direct positive target IDs. Never use nearest-neighbor distances to generate semantic labels.
4. Start the 10k retrieval subset with the union of target IDs. Fill remaining positions with a seeded random sample of eligible nonquery IDs from the canonical questions. Extend to 100k and 500k using a single deterministic ordered sequence of additional IDs, without replacement. Prefer enough train-group questions in the 100k development subset to produce a useful number of labeled train pairs; a concrete policy is to fill the 10k and 100k subsets from train-group IDs first (after forced targets), then from other nonquery IDs if required. Fill 500k from all remaining nonquery IDs. Report the resulting train-pair count and class balance. Freeze this policy before comparison.
5. Train using only original labeled pairs whose endpoints are both in the supervised train partition **and** in the fixed 100k development subset. This is a conservative interpretation of the brief's 100k subset; it may yield fewer labeled pairs than sampling 100k pairs. Record the actual number and agree any alternative with Member 2/instructor before changing it. Do not train using 500k retrieval corpus labels.

If 2,000 queries cannot be selected, required target union exceeds 10k, 500k eligible corpus IDs do not exist, or too few train pairs survive, stop the real-data preparation with a clear error and audit. Report the conflict; do not silently reduce corpus sizes or switch denominators. For a smoke fixture, parameterize counts and sizes explicitly and mark artifacts `source: synthetic`.

All subsets contain the same target IDs so scaling does not change relevance. Optionally add 50k to observe an additional tenfold scaling step; this is coordinated by Member 2. Preserve the exact same split for all seeds.

### 4.4 Shared artifacts and validation

```text
artifacts/
├── corpus.csv                  # qid,text; exactly the 500k indexed IDs
├── queries.csv                 # qid,text,split; validation or test
├── ground_truth.json           # string qid keys -> int target lists
├── subsets/
│   ├── corpus_10000.npy        # ordered int64 IDs
│   ├── corpus_100000.npy
│   └── corpus_500000.npy
└── embeddings/                # Section 10

data/processed/
├── train_pairs.csv             # qid1,qid2,is_duplicate
├── split_assignments.csv       # qid,group_id,split
└── split_manifest.json         # counts, policies, fingerprints
```

Use `corpus.csv` in the exact order of the full subset manifest. `queries.csv` in stable order (e.g. validation then test, sorted IDs within each). Evaluation selects queries by the `split` column and IDs, never inferred row position. Share these files with Member 2 immediately, before training.

Fingerprint protocol: compute SHA-256 over the written UTF-8 CSV bytes with explicit column order, LF line endings, stable sorting/order and no index. `corpus_id_set_id` may be SHA-256 over sorted IDs encoded as little-endian int64 bytes (add separate ordered CSV hash for text provenance). `query_split_id` is the SHA-256 of the canonical `queries.csv` bytes; separately hash ground truth and split assignments. Freeze files, not just seeds. For development-only embedding exports fingerprint the actual corpus IDs, and retain the full manifest hash in metadata.

Tests: uniqueness, all pairs refer to valid IDs, no group crosses splits, no held-out IDs in train pairs, all train endpoints in 100k, all queries outside the index, all relevance targets in 10k, nonempty targets, nested subsets, exact expected counts, identical rerun manifests, and no contradictory duplicate edges after cleaning. Record all checks in `split_manifest.json`.

## 5. Preprocessing, vocabulary and GloVe

Use one shared word-level tokenizer for every encoder. Normalize NFC, collapse whitespace and lowercase. Use a deterministic Unicode-aware regex such as `r"\w+(?:['’]\w+)*|[^\w\s]"` to retain punctuation and internal apostrophes; document how it handles digits and underscores. Do not use BERT tokenization. Truncate to the first 64 tokens. Measure full token lengths before truncation for E3; report truncation counts.

Build vocabulary from texts that appear in supervised train pairs only. Reserved IDs: `<PAD>`=0 and `<UNK>`=1. Sort the remaining vocabulary by decreasing frequency, breaking ties lexicographically. Keep a vocabulary manifest with tokenizer parameters and hash. For each vocabulary word, use its exact lowercase GloVe entry if present. Missing GloVe words or unseen words map to the single shared `<UNK>` embedding; optionally keep a token-to-UNK lookup, but do not create different random untrained vectors per missing word. Use a fixed nonzero UNK vector, e.g. NumPy seed 42 standard normal with std 0.05. PAD row is exactly zero. Freeze table across every encoder and experimental seed; count unknown tokens per split.

Stream the GloVe file, loading only needed words; validate 300 numeric dimensions and finite values. Save `embedding_table.npy` (float32) and `vocab.json`, plus `tokenizer.json`/manifest and file checksums. Use `nn.Embedding.from_pretrained(table, freeze=True, padding_idx=0)` for neural models and BoW.

Tensor contract:

| Tensor | Shape | Dtype / semantics |
|---|---|---|
| token IDs | B × T | torch.long |
| valid mask | B × T | bool, True = real token |
| lengths | B | int64, positive |
| GloVe inputs | B × T × 300 | float32 or autocast |
| neural token states | B × T × 256 | float |
| sentence vectors | B × d | d=256 neural, 300 BoW |
| pair label | B | float32 0 or 1 |

Use right padding with dynamic batch length at most 64. Each pair batch contains two independently padded sides; optional combined padding and one concatenated model call is allowed if embeddings are equivalent and order is restored. Training batch size means pairs, not total questions. Cache token IDs keyed by canonical ID if feasible to avoid repeated tokenization; avoid materializing huge padded GPU arrays. Reject all-padding input before forwarding. Ensure added right padding cannot change inference output beyond floating point tolerance.

## 6. Encoder architecture and pooling

```mermaid
flowchart TD
    A[Token IDs B x T] --> B[Frozen GloVe B x T x 300]
    B --> C[BoW mean]
    B --> D[RNN tanh]
    B --> E[LSTM]
    B --> F[GRU]
    B --> G[Projection 300 to 256]
    G --> H[Positional encoding]
    H --> I[Transformer encoder x2]
    D --> J[Masked pooling]
    E --> J
    F --> J
    I --> J
    C --> K[Raw B x 300]
    J --> L[Raw B x 256]
```

### 6.1 BoW baseline

Mean of valid frozen word vectors, including UNK positions under the common policy. Exclude PAD. No neural optimizer, no trainable projection, no length normalization at export. Shape `(B,300)`. Under token permutation of the retained sequence, output should be invariant within floating tolerance. Reuse the deterministic baseline across seeds (same vocab and table), but produce valid per-seed run references and report std 0 if results are identical.

### 6.2 Recurrent models

Implement a common recurrent class selecting `nn.RNN(nonlinearity='tanh')`, `nn.LSTM` or `nn.GRU` with `input_size=300`, `hidden_size=256`, `num_layers=1`, `batch_first=True`, `bidirectional=False`. Do not pass recurrent dropout expecting it to operate with one layer. The selected default has no extra recurrent dropout; keep any added regularization configurable and documented. Use packed sequences:

```python
lengths = valid_mask.sum(1)
packed = torch.nn.utils.rnn.pack_padded_sequence(
    embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
)
packed_output, state = self.recurrent(packed)
hidden, _ = torch.nn.utils.rnn.pad_packed_sequence(
    packed_output, batch_first=True, total_length=token_ids.size(1)
)
z = pool(hidden, valid_mask, self.pooling)
```

Use the last valid hidden output for `last`, not the padded final timestep and not LSTM cell state. RNN/LSTM/GRU use the same pooling function and no additional classification head. Output size is 256. Report parameter counts including and excluding frozen embeddings so architecture capacity differences are visible.

### 6.3 Encoder-only Transformer

Project GloVe vectors with a learned linear layer from 300 to 256. Add sinusoidal positional encoding for positions 0–63, registered as a buffer (or equivalent fixed positional implementation; do not omit). Use two `nn.TransformerEncoderLayer` blocks with `d_model=256`, `nhead=4`, `dim_feedforward=512`, `dropout=0.1`, `activation='gelu'`, `batch_first=True`, `norm_first=False`. Use full bidirectional self-attention, not a causal mask. Initialize layers independently after `nn.TransformerEncoder` construction (PyTorch may clone initial parameters; use consistent seeded init, e.g. Xavier for matrices, zero biases, LayerNorm weight one). Keep GloVe frozen.

```python
x = self.projection(self.embedding(token_ids))
x = x + self.positional_encoding[:, :x.shape[1], :]
hidden = self.transformer(x, src_key_padding_mask=~valid_mask)
z = pool(hidden, valid_mask, self.pooling)
```

Padding mask polarity is inverted: `True` in `src_key_padding_mask` means ignore. No decoder, no next-token prediction, no cross-attention, no pretrained BERT weights. Check that supported PyTorch versions handle padding and evaluation consistently; disable optional nested-tensor optimizations if needed for correctness. No output L2 normalization in the encoder.

```mermaid
flowchart TD
    A[GloVe B x T x 300] --> B[Linear projection B x T x 256]
    B --> C[Add positional encoding]
    C --> D[4-head self attention with padding mask]
    D --> E[Residual and layer norm]
    E --> F[FFN 256 to 512 to 256]
    F --> G[Residual and layer norm]
    G --> H[Repeat for second block]
    H --> I[Masked mean / last / max]
    I --> J[Sentence embedding B x 256]
```

### 6.4 Pooling implementations

Use boolean masks and enforce at least one valid token. A reference implementation:

```python
def pool(h, mask, mode):
    lengths = mask.sum(dim=1)
    if (lengths == 0).any():
        raise ValueError('all-padding sequence')
    if mode == 'mean':
        valid = h.masked_fill(~mask[..., None], 0)
        return valid.sum(dim=1) / lengths[:, None].to(h.dtype)
    if mode == 'max':
        return h.masked_fill(~mask[..., None], float('-inf')).amax(dim=1)
    if mode == 'last':  # right-padding contract
        row = torch.arange(h.shape[0], device=h.device)
        return h[row, lengths - 1]
    raise ValueError(f'unsupported pooling: {mode}')
```

For Transformer `last` means last valid contextual token, not a recurrent state. BoW supports mean only. Explicitly reject unsupported encoder/pooling combinations rather than silently substituting. Ensure the factory infers 300 or 256; optional `output_dim` is a validation override, not a reason to add an arbitrary learned projection. Leave that override out of the shared base config so switching `encoder.type` alone works for default mean variants.

## 7. Shared Siamese training pipeline

```mermaid
flowchart TD
    A[Question 1 token IDs] --> C[Same encoder instance f_theta]
    B[Question 2 token IDs] --> C
    C --> D[Raw z1 and z2]
    E[QQP label y] --> F[Margin contrastive loss]
    D --> F
    F --> G[Backpropagation]
    G --> H[AdamW update shared theta]
```

Train independent embeddings, not a cross-encoder jointly attending to both questions. `z1 = encoder(ids1, mask1)` and `z2 = encoder(ids2, mask2)` must call the same parameter object. Use labeled QQP positive and negative pairs only; preserve natural label distribution, shuffle deterministically and report it. No unlabeled random negatives or hard-negative mining in the main controlled comparison.

Selected objective (raw Euclidean margin loss, consistent with the previous plan):

$$D_i = \|z_{1,i}-z_{2,i}\|_2$$
$$L=\frac{1}{B}\sum_i [y_iD_i^2 + (1-y_i)\max(0,m-D_i)^2]$$

`y=1` denotes a duplicate, `y=0` a nonduplicate, and margin `m=1`. Calculate the norm/loss in float32 even under AMP. Do not invert labels using a convention from another contrastive-loss implementation.

```python
def contrastive_loss(z1, z2, labels, margin=1.0):
    d = torch.linalg.vector_norm(z1.float() - z2.float(), dim=1)
    y = labels.float().reshape(-1)
    return (y * d.square() + (1-y) * torch.relu(margin-d).square()).mean()
```

This objective acts on raw Euclidean distances while default evaluation uses cosine; this is a deliberate fixed baseline, not a guarantee of optimal cosine retrieval. Log embedding norm statistics and collapsed/near-zero outputs. If a normalized contrastive objective is later tested, label it as a separate controlled variant and apply it consistently, never silently change only one model.

| Setting | Selected value |
|---|---|
| Optimizer | AdamW, trainable parameters only |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 128 labeled pairs |
| Margin | 1.0 |
| Gradient clipping | global norm 1.0 |
| Maximum epochs | 10 |
| Early stopping | patience 2 completed validation checks |
| Selection | best validation semantic Recall@10 |
| Experimental seeds | 42, 43, 44 |
| GPU cap | 40 minutes per seed per trained variant |
| Device | CUDA for main runs; CPU smoke tests |
| Mixed precision | disabled by default for simplicity; enable consistently if needed |

The 40-minute cap conservatively divides two hours across three seeds. The brief does not settle whether it is per seed or total; do not exceed the conservative interpretation without instructor confirmation. Treat a separately trained LSTM-last as its own variant and budget. The latest agreed conversation specified 10 max epochs and weight decay 1e-4, superseding the older Member 1 draft's 5/0.01. A time cap, not an epoch target, is the hard resource limit. Same cap, data and batch size for comparable variants; early stopping may result in unequal realized compute, which must be reported. Count training plus validation and checkpoint overhead during each training run against the cap. Record export/index time separately; if the instructor counts those against the GPU limit, account for them too.

### 7.1 Reproducibility and training loop

- Set Python, NumPy, Torch CPU/CUDA RNG seeds. Set DataLoader generator and worker seeds; keep data split and frozen vocabulary constant across experimental seeds. Use deterministic operations where available and document nondeterministic CUDA behavior; no false bitwise-reproducibility claims.
- Make a separate run directory per variant and seed; save resolved config, source hashes, git commit if available, hardware and parameter count before training. Use the same train example order for a given seed across variants.
- Each step: transfer batch, zero grads (`set_to_none=True`), forward both branches, compute loss, backward, unscale if AMP, clip gradients, optimizer step. Detect nonfinite losses and gradients; fail with actionable diagnostics. Accumulate sample-weighted loss.
- Use the fixed 100k development index and validation queries for checkpoint selection. Evaluate after each complete epoch or a common predeclared step interval if epochs cannot fit. For time-capped interrupted epochs, run a final validation only if remaining budget permits. Reserve enough time based on measured validation runtime. If no valid checkpoint exists, mark run incomplete rather than export unselected weights as best.
- Set `model.eval()` and use no gradients for validation. Use exact cosine search from Section 8. Never use test queries to pick epochs, architecture settings or margins.
- Save best and latest checkpoint atomically (temporary file then rename). Record global step, epoch, RNG states, optimizer state, best score, elapsed budget and config. On resume, do not reset the accumulated budget or split. Best-checkpoint tie: keep earlier step on equal score. Stop when patience, maximum epochs or budget reached.
- Log step/epoch training loss, validation recall, validation duration, examples/sec, steps, learning rate, elapsed time, norm statistics and optional GPU peak allocated memory. Include final status `complete`, `budget_limited` with usable best checkpoint, `failed` or `incomplete`.

```mermaid
flowchart TD
    A[Config and seeded run] --> B[Train batch]
    B --> C[Loss and optimizer step]
    C --> D{Validation due?}
    D -->|No| E{Budget available?}
    D -->|Yes| F[Exact validation recall]
    F --> G[Update best checkpoint and patience]
    G --> E
    E -->|Yes and not stopped| B
    E -->|No or stop| H[Load best validation checkpoint]
    H --> I[Final evaluation and export]
```

Checkpoint loading must verify the encoder type, pooling, embedding dimension, vocabulary/table fingerprints and split identity. Store model weights and optimizer state separately if helpful; only load trusted local checkpoints, using restricted weights-only loading where supported. Supply tokenizer/table and config with a loadable inference checkpoint. Do not require a GPU to reload a trained model for CPU demos. Test save/reload inference equivalence.

## 8. Exact semantic retrieval evaluator

Member 1 must be able to validate models without Member 2. Implement a minimal exact cosine reference using FAISS CPU, with fixed thread count (suggested default 1; record it). Use `IndexFlatIP` with L2-normalized copies of corpus and query vectors. Never mutate original embeddings. For development/validation select exactly the 100k ordered corpus IDs and validation query IDs from the shared manifests. For final experiments use the same fixed 100k corpus unless explicitly labeled full-scale. Member 2 runs full-scale search benchmarks using shared exported checkpoints/vectors.

1. Encode the selected corpus and queries in batches with the same checkpoint and pooling.
2. Validate float32, finite elements, nonzero norms, unique IDs, alignment, no query in corpus, and sufficient corpus size. Reject invalid rows (including near-zero norm, e.g. <= 1e-12) with the affected IDs; do not silently remove them.
3. L2-normalize contiguous float32 copies and use FAISS exact inner product; map returned row positions to original `int64` IDs. FAISS returns scores first, positions second. Never mistake positions for question IDs.
4. Return best-first `(ids, scores)` of shape `(Q,k)`. The normal protocol has at least 10 eligible vectors. For toy tests use `min(k,N)` then pad missing with ID `-1`, score `NaN`. Ignore missing IDs in recall. Where equal scores occur, sort returned candidates by ascending ID within ties; exact boundary ties can select different valid IDs in FAISS, so document this limitation and use tie-aware tests. BoW may produce identical embeddings for distinct questions; report boundary ties when relevant.

For every query q, define `G(q)` as the fixed set of directly labeled relevant corpus IDs and `R_k(q)` as the set of retrieved IDs after excluding invalid/self IDs. Semantic recall is:

$$\mathrm{Recall@10}=\frac{1}{|Q|}\sum_{q\in Q}\frac{|R_{10}(q)\cap G(q)|}{|G(q)|}.$$

Reject empty ground truth in real runs. Verify all relevant IDs exist in every benchmark subset. Average over queries, not over pairs; no automatic transitive positives and no assumption that unlabeled questions are negative. A query with more than ten known positives cannot attain recall 1 at k=10; report this coverage ceiling if material. QQP relevance is incomplete, so a non-hit is not proof a result is unrelated. ANN recall (overlap with exact vector neighbors divided by k) is a separate metric owned by Member 2; do not substitute it for semantic recall.

Example recall implementation (input validation and ID mapping belong in caller):

```python
def semantic_recall_at_k(query_ids, retrieved_ids, ground_truth, k=10):
    if len(query_ids) == 0 or len(query_ids) != len(retrieved_ids):
        raise ValueError('invalid query/result alignment')
    recalls = []
    for qid, row in zip(query_ids, retrieved_ids):
        qid = int(qid)
        relevant = set(map(int, ground_truth[str(qid)]))
        if not relevant or qid in relevant:
            raise ValueError(f'invalid relevance for {qid}')
        found = {int(x) for x in row[:k] if int(x) >= 0 and int(x) != qid}
        recalls.append(len(found & relevant) / len(relevant))
    return float(np.mean(recalls)), np.asarray(recalls, dtype=np.float64)
```

Save per-query retrieval IDs/scores and recall, corpus size, query split, checkpoint hash, seed, metric, normalization, encoding time and retrieval-only timing. Avoid computing an entire 2,000 × 500k dense score matrix in memory. Batch FAISS retrieval and inference. For latency, use single queries after warmup, `time.perf_counter_ns()` and CUDA synchronization around GPU encoding. Report encoding-only and search-only separately (and end-to-end when measured); batch inference throughput is not single-query latency. The official <50 ms goal applies to the combined system; Member 2 performs final index comparisons. Use the same time units and warmup/timing policy as Member 2.

## 9. Required experiments — E1, E3, E4

Run with frozen checkpoints and test set only after tuning is complete. Use identical 100k corpus, test query IDs, relevance labels, exact cosine index and seeds across variants. Final report also supports the full-scale plots owned by Member 2. Report mean and sample standard deviation across seed-level means (`np.std(values, ddof=1)`); do not treat 3,000 query outcomes as 3,000 independent training seeds. Keep run-level data and counts. For deterministic BoW repeat/reference the same output under all seeds, label deterministic, and report zero across-seed variation when identical. Do not fabricate missing seeds or present two runs as three.

### E1 — Query word-order sensitivity

Question: How much does Recall@10 drop when query word order is shuffled for each encoder?

- Use all five default mean-pooling encoders and their trained/frozen checkpoints. Encode unmodified indexed corpus once per model/seed. Use normal test query embeddings for the baseline.
- Shuffle the token sequence of each test query **after truncating to the first 64 tokens but before padding**. Shuffle the retained token sequence (including punctuation, consistently) using an independent deterministic permutation derived from split seed 42 and qid, e.g. `np.random.SeedSequence([42, qid_low32, qid_high32])`. Use the same permutations across encoders and all training seeds. Do not shuffle PAD; do not re-tokenize a joined string that could change tokenization. Record unchanged permutations for single-token/repeated-token inputs.
- Keep the query ID, labels, index, checkpoint, corpus, metric and k fixed. No retraining, no shuffling corpus questions. Export separate query-only artifacts if needed, never overwrite normal query embeddings.
- Measure original and shuffled recall for each seed, absolute drop in percentage points `100*(R_original - R_shuffled)` and optional relative drop (undefined if original is zero). Aggregate paired drops across seeds. Negative drops are possible and must be reported. Include number of queries and effective shuffle rate.
- Plot grouped bars (original/shuffled recall, error bars over seeds) and/or a paired drop plot. Expect BoW invariance within floating point tolerance because it ignores order; report numerical or retrieval tie effects. Neural encoders may degrade by varying amounts; don't assume a particular ranking before measurement.

```mermaid
flowchart LR
    A[Retained query token sequence] --> B[Original order]
    A --> C[Fixed permutation]
    B --> D[Same frozen encoder]
    C --> D
    D --> E[Same exact corpus index]
    E --> F[Paired semantic recall comparison]
```

### E3 — Performance by query length

Question: Where do RNN, LSTM, GRU and Transformer performance curves separate as question length grows?

- Use original test queries and default mean-pooling checkpoints. Use original tokenized length **before truncation**, with fixed boundaries 1–8, 9–16, 17–32, 33+. The neural model still consumes at most 64 tokens. Log original and retained lengths, count truncated queries and report the limitations of the longest bucket.
- Assign query bins once and save the mapping by qid. Compute recall per query first, then average within each bucket for each seed. The same queries must belong to the same bucket for all encoders and seeds. Report bucket population. If a bucket is empty, report NA (not zero); do not merge bins selectively after seeing scores. Small buckets imply unstable conclusions.
- Plot recall vs length category with one line per neural encoder and sample-std error bars; optionally include BoW as an additional baseline. Use equal categorical spacing and annotate counts. Explain any separation using recurrence, gated memory, self-attention, truncation and the data distribution, not unsupported causal claims.

### E4 — LSTM pooling comparison

Question: Does last-state or mean pooling work better for long questions?

- Main variant `lstm` uses masked mean; additional variant `lstm_last` uses last valid hidden state. Train them separately under the same train pairs, seed values, GloVe table, architecture, optimizer, maximum budget and checkpoint selection protocol. Within a seed, initialize common recurrent weights identically by using the same factory and initialization order. Change only `encoder.pooling`.
- Evaluate on the same exact cosine corpus and test queries, especially the 17–32 and 33+ bins; report combined long-query recall (>=17 tokens) and all-query recall. Keep the two checkpoint spaces and corpus/query embeddings separate. Comparing pooling methods at inference with one checkpoint is a different ablation and is not the primary comparison.
- Support `max` in code and unit tests; full max-pooling training is optional. If run, use the same protocol and record it as a separate variant.
- Plot grouped bars of mean vs last across length bins and report paired recall differences. Discuss potential information loss in final-state compression versus aggregation, and how training/length distribution may affect results. Do not assume mean necessarily wins.

### 9.4 Results schemas

Use CSV and JSON in `results/member1/` with explicit run identifiers. Recommended seed-level table:

```text
experiment,variant,encoder,pooling,seed,checkpoint_id,corpus_size,query_split,condition,length_bucket,n_queries,recall_at_10,mean_search_ms,mean_encode_ms,train_seconds,status
```

Store per-query rows separately: `experiment,variant,seed,qid,original_length,retained_length,condition,recall_at_10,retrieved_ids` (JSON-encoded list or separate JSONL). Aggregate to `summary.csv` with `n_seeds,mean_recall_at_10,std_recall_at_10,mean_drop_pp,std_drop_pp` as appropriate. Use actual numeric decimals in files and clear units in plots. Use Matplotlib with labeled axes, legends and error bars; save PNG and optionally SVG. Do not write hypothetical numbers to final results directories.

## 10. Frozen embedding export and Member 2 integration

Use exactly the agreed file contract; Member 2 must not need PyTorch to load offline vector artifacts. Each default variant/seed produces five files:

```text
artifacts/embeddings/
├── bow/seed_42/...
├── bow/seed_43/...
├── bow/seed_44/...
├── rnn/seed_42/...
├── lstm/seed_42/...
├── lstm_last/seed_42/...
├── gru/seed_42/...
└── transformer/seed_42/
    ├── corpus_embeddings.npy
    ├── corpus_ids.npy
    ├── query_embeddings.npy
    ├── query_ids.npy
    └── metadata.json
```

All trained variants have seed_42, seed_43, seed_44 subdirectories with the same schema. Default mean maps to plain family name; `last`/`max` map to family suffixed by `_last`/`_max`. Confirm that Member 2's resolver follows this convention; do not rename existing artifacts unilaterally. BoW can reuse deterministic arrays using documented local links or copies (ensure all three seed paths resolve on the receiver's filesystem).

| File | Shape | Dtype |
|---|---|---|
| `corpus_embeddings.npy` | (N,d), normally N=500000 | float32, C-contiguous |
| `corpus_ids.npy` | (N,) | int64 |
| `query_embeddings.npy` | (2000,d), both validation and test | float32, C-contiguous |
| `query_ids.npy` | (2000,) | int64 |
| `metadata.json` | object | UTF-8 JSON |

`d=300` for BoW, `d=256` neural. IDs unique/nonnegative; -1 reserved by search. All vectors finite and nonzero. The query matrix contains **both** validation and test queries, not just 1,000 test queries; select split via `queries.csv`. Raw unnormalized vectors, always. Row i of vectors matches row i of the associated ID array. No pickle, no tensors, no accidental normalization or shuffled corpus order.

Example metadata (illustrative placeholders must be replaced with computed values, not copied as facts):

```json
{
  "source": "qqp",
  "encoder": "transformer",
  "pooling": "mean",
  "seed": 42,
  "checkpoint_id": "sha256:<actual-checkpoint-hash>",
  "dimension": 256,
  "dtype": "float32",
  "normalized": false,
  "corpus_size": 500000,
  "query_count": 2000,
  "corpus_id_set_id": "sha256:<actual-sorted-id-hash>",
  "query_split_id": "sha256:<actual-queries-csv-hash>",
  "vocabulary_sha256": "<actual-hash>",
  "glove_sha256": "<actual-hash>",
  "corpus_text_sha256": "<actual-hash>",
  "ground_truth_sha256": "<actual-hash>",
  "export_batch_size": 256
}
```

The required keys through `query_split_id` are the shared required schema. Additional provenance fields are recommended; include resolved config, code commit (if available), actual device, file hashes and ID-order fingerprints. Use actual hashes for provenance. For BoW use a stable fingerprint of its tokenizer, table and pooling instead of an invented trained checkpoint.

Export procedure:

1. Load exact selected checkpoint, vocabulary and configuration. Switch to evaluation mode, disable gradient tracking. Use explicit inference batch size (default 256, lower if OOM; record). Encode in shared manifest order, not DataLoader shuffle order.
2. Allocate `.npy` files via `numpy.lib.format.open_memmap` for vectors; write batches directly, cast to float32 on CPU. Save IDs as int64. Flush files. Verify actual shape, dtype, row order, finiteness and nonzero norm in bounded chunks. Test a random sample against direct inference from matching texts.
3. Write metadata only after validation. Stage in a temporary sibling directory, publish the complete version via rename when target does not exist. For replacing an existing export, use a versioned directory and explicit pointer or controlled rename/backup; do not expose a half-written directory. Never combine artifacts from mismatched checkpoints.
4. Export 100k early for Member 2 integration; put it in an explicitly versioned development location or coordinate a controlled replacement by full 500k export. Keep metadata size and IDs truthful. Full-scale subsets are selected from full matrix by ID, without retraining. For `lstm_last`, 100k is sufficient for E4 unless full-scale pooling experiments are agreed; do not claim 500k exports if only 100k were generated.
5. For shuffled queries, use `results/member1/shuffled/<variant>/seed_<seed>/` with query vectors/IDs and metadata referencing unchanged corpus/checkpoint, `query_condition: shuffled`, permutation policy and seed. Do not overwrite normal query arrays.
6. Provide Member 2 a loadable checkpoint plus callable `Encoder.encode(texts)` for live text queries and end-to-end latency. Document exact model loading command. Coordinate shared storage and verify checksums after transfer; do not commit large binary arrays directly to Git.

```mermaid
flowchart LR
    A[Member 1 data manifests] --> B[Member 2 synthetic development]
    A --> C[Member 1 training and exact evaluation]
    C --> D[100k early vector export]
    D --> E[Integration smoke test]
    C --> F[500k final vector export]
    B --> E
    E --> G[Final search benchmarks]
    F --> G
```

Integration gate: Member 2 loads arrays without neural dependencies, validates row mappings and metadata, and matches Member 1's exact cosine semantic recall on a fixed subset within numeric/tie tolerance. Normal search must reject mismatched model spaces; E6 deliberately uses GRU queries against Transformer corpus embeddings of dimension 256, with an explicit override and otherwise identical IDs, seed and corpus. Member 1 supplies both compatible original exports; do not attempt to align their vector spaces, since that would invalidate E6.

## 11. Configuration and command-line implementation

Use shared YAML with a base config plus small variant overrides. Preserve Member 2's `search` and `evaluation` keys. Merge nested mappings predictably (document precedence: base < variant < explicit CLI overrides). Validate unknown keys or warn for agreed extension fields; never ignore contradictory dimension/architecture settings. Save the resolved YAML for every run. `encoder.output_dim` is optional and inferred, so default-mean family switches require only one config line.

```yaml
seed: 42
data:
  corpus_size: 100000
  split_seed: 42
  artifacts_root: artifacts
  qqp_path: data/raw/questions.csv
  glove_path: data/raw/glove.6B.300d.txt
  validation_queries: 1000
  test_queries: 1000
  subset_sizes: [10000, 100000, 500000]
  supervised_ratios: [0.8, 0.1, 0.1]
encoder:
  type: lstm
  pooling: mean
  word_embedding_dim: 300
  hidden_dim: 256
  recurrent_layers: 1
  transformer_layers: 2
  attention_heads: 4
  feedforward_dim: 512
  dropout: 0.1
  freeze_word_embeddings: true
text:
  max_length: 64
  lowercase: true
  padding: right
training:
  optimizer: adamw
  learning_rate: 0.001
  batch_size: 128
  weight_decay: 0.0001
  margin: 1.0
  gradient_clip_norm: 1.0
  max_epochs: 10
  patience: 2
  gpu_budget_minutes_per_seed: 40
  mixed_precision: false
search:
  index: hnsw
  metric: cosine
  normalize: true
  top_k: 10
  lsh:
    n_bits: 12
    n_tables: 16
    fallback: none
  ivf:
    nlist: 512
    nprobe: 16
  hnsw:
    M: 32
    ef_construction: 200
    ef_search: 64
evaluation:
  batch_size: 1
  warmup_queries: 100
  repetitions: 3
  inference_batch_size: 256
  cpu_threads: 1
```

`evaluation.batch_size` is the agreed timing batch size, not throughput export batch size. For Member 1's semantic evaluation explicitly override `search.index: flat`, metric cosine and normalize true; do not accidentally evaluate an approximate index or require Member 2's implementation. Keep variant configs minimal, e.g. `configs/gru.yaml` contains `encoder: {type: gru}`; `configs/lstm_last.yaml` contains `encoder: {type: lstm, pooling: last}`. Document how the base is inherited. Provide one config per evaluated variant including search variants owned by Member 2. Persist per-seed resolved versions for exact reproduction.

Implement an actual CLI with helpful `--help` and nonzero exit on invalid inputs, using `argparse` or existing project framework. Suggested command contract (if existing CLI differs, maintain equivalent documented entrypoints):

```bash
# Data preparation: run once, share output files before training.
python -m src.cli prepare-data --config configs/base.yaml
python -m src.cli prepare-vocab --config configs/base.yaml

# CPU smoke run with generated miniature QQP and GloVe fixtures.
python -m src.cli smoke --device cpu
python -m pytest -q

# Baseline (no training): validation, test after protocol freeze, export.
python -m src.cli evaluate --config configs/bow.yaml --seed 42 --split validation
python -m src.cli export --config configs/bow.yaml --seed 42 --corpus-size 100000

# Example real run; run seeds sequentially on one GPU.
python -m src.cli train --config configs/lstm.yaml --seed 42 --device cuda
python -m src.cli evaluate --config configs/lstm.yaml --seed 42 --split test
python -m src.cli export --config configs/lstm.yaml --seed 42 --corpus-size 500000

# Explicit experiment commands; use frozen checkpoints, no implicit retraining.
python -m src.cli experiment --name word-shuffle --seeds 42 43 44
python -m src.cli experiment --name length-buckets --seeds 42 43 44
python -m src.cli experiment --name pooling-comparison --seeds 42 43 44

# Verify an exported artifact directory.
python -m src.cli validate-export --path artifacts/embeddings/lstm/seed_42
```

Provide a run-all script or CLI subcommand for sequential real runs of RNN/LSTM/GRU/Transformer and LSTM-last across all three seeds, with explicit flags for expensive work and resume. It must check data, GPU and disk first, preserve valid existing checkpoints unless explicitly asked to replace, and log failed runs. BoW needs no training; populate its three reproducible run references. No training should occur merely because importing a module or running a search demo.

## 12. Testing and acceptance criteria

Use pytest. All tests must run on CPU with small deterministic fixtures; optional CUDA tests should skip cleanly if not available. Fixture data must exercise positive/negative labels, repeated pairs, reversed edges, identical text with different IDs, missing rows, conflicting labels, positive chains, singleton questions, different sequence lengths, and non-contiguous IDs. Generate tiny fake GloVe rows of 300 floats; do not require downloading real files for unit tests.

| Area | Required tests |
|---|---|
| Cleaning | Pair deduplication, canonical ID mapping, conflict audit, no dangling pair IDs |
| Splits | Positive component indivisibility, no leakage, fixed seed reproducibility, target coverage, nested subset inclusion, infeasibility errors |
| Tokenizer | Unicode/case handling, negation and punctuation preservation, truncation, PAD/UNK, reproducibility, held-out vocabulary exclusion |
| GloVe | Valid dimensions, finite rows, frozen weights, zero PAD, fixed nonzero UNK |
| Batch | Masks True for real tokens, right padding, lengths, label dtype, batch size |
| Factory | All five default encoders, neural pooling swaps, unsupported names/contradictory dims raise |
| Encoder shapes | B×300 BoW, B×256 neural for varying batch lengths, B=1, empty text-list adapter |
| Padding | In eval mode a sentence encoded alone vs in longer padded batch is equal within tolerance; test all encoders/pooling modes |
| Pooling | Hand-computable mean/max/last on padded states, all-padding error, negative values for max |
| BoW | Order invariance for permutation of retained tokens, deterministic outputs across seeds |
| Transformer | Correct attention mask polarity, positional encoding affects token order in a controlled fixture, no causal mask, finite backward pass |
| Siamese | Both calls share model parameters, gradients on trainable weights, none on frozen GloVe |
| Loss | Identical positive pair yields zero; distant negative beyond margin yields zero; close negative nonzero; hand-calculated example; label convention correct |
| Training | Tiny separable dataset can overfit/decrease loss (use fixed fixture and tolerant criterion), validation only checkpoint selection, budget/resume logic via fake clock |
| Checkpoints | Save/load reproduces embeddings in eval mode, incompatible tokenizer/checkpoint rejected |
| Recall | Multiple relevant IDs, no-hit, duplicate result IDs, missing results, denominator, empty-ground-truth rejection |
| Retrieval | Known exact cosine rankings, noncontiguous IDs map correctly, ties handled/documented, raw arrays unchanged |
| Export | All five files, dtype/layout, finite/nonzero, ID row alignment, 2,000 query rule on real protocol, metadata, no overwrite of original query arrays |
| E1/E3/E4 | Fixed token permutations, unchanged BoW, length bucket boundaries, original vs retained length, separate pooling variant paths |
| CLI | Help, invalid config error, smoke pipeline runs end to end and reports synthetic source |

Reference hand calculation for the loss: with distances 0.5 for a positive and 0.25 for a negative, margin 1, mean loss is `(0.5**2 + (1-0.25)**2)/2 = 0.40625`. Use `allclose` tolerances rather than exact floating equality. For semantic recall, query with relevant IDs [11,22] and retrieved [11,99,-1] has recall 0.5; duplicates in retrieved results cannot inflate it.

Smoke test workflow: generate miniature canonicalizable fixture, use scaled-down query counts and corpus subsets explicitly, prepare vocabulary, evaluate BoW, initialize all neural encoders, train each for a few CPU batches, validate, save/load, export, evaluate and exercise experiment scripts. Keep smoke artifacts in a temporary directory separate from `artifacts/` and final results. Verify that Member 2 can read the mock export. A smoke pass proves interface behavior, not real QQP quality or throughput.

## 13. Execution order and checkpoints

| Phase | Implement / execute | Gate before proceeding |
|---|---|---|
| 1. Data | Environment, download/mount inputs, canonicalize, freeze splits/manifests | All split and target checks pass; Member 2 receives manifests |
| 2. Baseline | Tokenizer, GloVe table, BoW, exact evaluator | Baseline validation Recall@10 measured; 100k early export |
| 3. Neural components | Shared factory, recurrence, Transformer, pooling, loss | Unit tests and full CPU smoke pass |
| 4. Training | Shared loop, checkpointing, timed runs over 3 seeds, LSTM-last | Real checkpoints and actual validation scores; no budget violations |
| 5. Integration | Default 100k/500k exports, query files, checkpoint adapter | Member 2 validates compatibility and exact recall |
| 6. Experiments | E1, E3, E4 frozen test evaluation | Seed-level data and aggregate plots, no fabricated metrics |
| 7. Submission | README, run commands, result table contribution, report/defense | Reproducibility and demo rehearsed |

Official milestones: Day 1 data/baseline; Day 2 five encoder recalls; Day 3 distances/indexes (Member 2; assist integration); Day 4 stress tests and plots; Day 5 report and defense. The brief says to show each checkpoint to the instructor before moving on. Prioritize an early working baseline and 100k exports so Member 2 can integrate before all final runs finish.

Before Member 2 is ready, use local FAISS Flat evaluator and fixtures; do not wait for ANN code. Member 2 can develop against synthetic arrays with the same interface; publish real baseline exports as early as possible. Use a single shared split identity and avoid duplicate preprocessing implementations.

## 14. Deliverables and definition of done

### Code and reproducibility

- [ ] Shared corpus, pair cleaning, split manifests, relevance labels and nested subsets generated once and validated.
- [ ] Deterministic tokenizer/vocabulary/GloVe and common collator implemented.
- [ ] Five encoder families and supported pooling strategies implemented through a factory.
- [ ] Shared Siamese training loop, contrastive loss, validation selection, checkpoint loading and budget tracking implemented.
- [ ] CPU smoke and unit tests pass; real failures documented instead of hidden.
- [ ] One config per variant; one-line encoder/pooling swap works with appropriate cached checkpoint or explicit training command.
- [ ] README contains environment/data setup, exact commands, runtime/device notes, storage requirements, seeds and artifact provenance.

### Experiments and artifacts

- [ ] Five default encoders evaluated on identical fixed test queries with three seed references.
- [ ] RNN, LSTM, GRU, Transformer and LSTM-last trained across three seeds under declared budget, or missing runs explicitly marked incomplete.
- [ ] Semantic recall, latency information and per-seed results stored, aggregate mean ± sample std calculated correctly.
- [ ] E1, E3, E4 plots and interpretations produced from measured data, including bucket counts and limitations.
- [ ] Full-scale raw embeddings for default encoders, combined query embeddings, IDs and metadata delivered to Member 2; pooling variant exported at required scale.
- [ ] Live text encoding adapter loads each chosen checkpoint. Member 2 can run side-by-side top-five demo using two encoders with their own matched indexes.
- [ ] E6-compatible GRU and Transformer artifacts available for deliberate mismatch experiment.

### Submission coordination

The official team deliverables are a Git repository, one config per variant and README reproducing numbers; results table and recall-versus-latency curves for encoder × index; a report of at most four pages, answering experiments through evidence rather than Q&A; ten-minute defense and live component swap. Member 1 contributes encoder findings, training/time and memory measurements, model parameter counts, E1/E3/E4 plots and a working inference adapter. Member 2 owns the main encoder × index curves, ANN comparisons and full-system latency. Do not claim the <50 ms goal achieved until actual full-scale measurements support it.

## 15. Explicit decisions, uncertainties and source basis

The assignment fixes encoder families, pooling/distance/index alternatives, one-line swapping, 100k development/500k scaling, Siamese contrastive training, three-seed reporting, fixed data/splits/budget and 2 GPU-hours per variant. It does **not** specify a particular tokenizer, hidden depth, pretrained Transformer policy, exact training split ratios, exact 100k pair-vs-question interpretation, loss formula, margin, latency percentile or whether the GPU cap includes all three seeds and exports. This specification resolves these for implementation using the selected lightweight GloVe-based architectures, direct-pair ground truth, conservative aggregate time cap and explicit split policy. These are not experimentally established optima.

Potential blockers: canonicalized QQP may not contain enough usable questions or target IDs for the exact selected sizes; actual files/GPU may be unavailable; training/evaluation could exceed budget; same-dimensional embeddings can be incompatible; raw contrastive training may produce near-zero outputs or weak cosine retrieval. Fail visibly and report evidence, rather than silently changing the protocol. The team should confirm ambiguities with the instructor if they materially affect execution. Model and index hyperparameters remain configurable; freeze any changes before final test comparisons. This document supersedes older Member 1 defaults (10 epochs, weight decay 0.0001) but preserves the Member 2 artifact and search contracts. Code examples are implementation references, not tested end-to-end code or measured results.

Source documents (repository/project attachments):

- `Project 1 Semantic search engine (1).pdf`, pp. 2–4: scenario, pipeline, comparison rules, data and compute; p. 5: seven required experiments; pp. 6–8: milestones, deliverables, grading.
- `similarity_search.pdf`, pp. 5–9: embedding/search concepts; pp. 14–20: metrics and normalization; pp. 24–25: exact search; pp. 57–62: consistent embedding spaces and evaluation.
- `Member_2_Similarity_Search.md`, Sections 3, 10, 12: frozen shared artifact format, evaluation protocol, YAML and search contract.
- `Member_1_Representation_Learning.md`: prior representation-learning design; latest agreed conversation decisions take precedence where defaults differ.

**Final agent instruction:** Implement the specification incrementally, run real checks, and deliver reproducible code. Do not stop at describing what should be implemented. Do not claim completion for steps you did not execute.
