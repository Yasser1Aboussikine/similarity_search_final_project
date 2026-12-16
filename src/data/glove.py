"""Train-only vocabulary, frozen GloVe embedding table and the shared token cache.

Vocabulary: tokens of questions that appear in supervised train pairs only, sorted
by decreasing frequency (one count per unique question occurrence), ties broken
lexicographically. Train tokens without an exact lowercase GloVe entry are NOT given
their own row; they (and any unseen token) map to the single shared <UNK> row.
Table: row 0 <PAD> = exact zeros; row 1 <UNK> = NumPy seed-42 N(0, 0.05^2) (fixed,
nonzero); other rows = GloVe vectors. Frozen across all encoders and seeds.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.tokenizer import PAD_TOKEN, UNK_ID, UNK_TOKEN, TokenCache, Tokenizer, encode_many, tokenize
from src.utils import save_npy, sha256_file, write_json

log = logging.getLogger(__name__)

GLOVE_DIM = 300
UNK_SEED = 42
UNK_STD = 0.05


def unk_vector(dim: int = GLOVE_DIM) -> np.ndarray:
    return (np.random.default_rng(UNK_SEED).standard_normal(dim) * UNK_STD).astype(np.float32)


def stream_glove(path: str | Path, wanted: set[str], dim: int = GLOVE_DIM) -> dict[str, np.ndarray]:
    """Read only the wanted words from a GloVe text file, validating each kept row."""
    found: dict[str, np.ndarray] = {}
    with Path(path).open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            word, _, rest = line.rstrip("\n").partition(" ")
            if word not in wanted or word in found:
                continue
            parts = rest.split(" ")
            if len(parts) != dim:
                raise ValueError(f"GloVe line {line_no} ({word!r}) has {len(parts)} values, expected {dim}.")
            vec = np.asarray(parts, dtype=np.float32)
            if not np.isfinite(vec).all():
                raise ValueError(f"GloVe line {line_no} ({word!r}) contains non-finite values.")
            found[word] = vec
    return found


def build_vocab_and_table(
    processed_dir: str | Path,
    artifacts_dir: str | Path,
    glove_path: str | Path,
    vocab_dir: str | Path,
    max_length: int = 64,
    glove_dim: int = GLOVE_DIM,
) -> dict[str, Any]:
    proc = Path(processed_dir)
    vdir = Path(vocab_dir)
    questions = pd.read_csv(proc / "questions.csv", dtype={"qid": np.int64, "text": str}, keep_default_na=False)
    train_pairs = pd.read_csv(proc / "train_pairs.csv", dtype=np.int64)
    assignments = pd.read_csv(proc / "split_assignments.csv", dtype={"qid": np.int64, "group_id": np.int64, "split": str})

    text_of = pd.Series(questions["text"].to_numpy(), index=questions["qid"].to_numpy())
    train_qids = np.unique(np.concatenate([train_pairs["qid1"].to_numpy(), train_pairs["qid2"].to_numpy()]))
    counts: Counter[str] = Counter()
    for text in text_of.reindex(train_qids).tolist():
        counts.update(tokenize(text))

    glove = stream_glove(glove_path, set(counts), dim=glove_dim)
    in_glove = sorted((t for t in counts if t in glove), key=lambda t: (-counts[t], t))
    vocab = [PAD_TOKEN, UNK_TOKEN] + in_glove
    table = np.zeros((len(vocab), glove_dim), dtype=np.float32)
    table[UNK_ID] = unk_vector(glove_dim)
    for i, tok in enumerate(in_glove, start=2):
        table[i] = glove[tok]

    tokenizer = Tokenizer(vocab, max_length=max_length)
    tokenizer.save(vdir)
    save_npy(vdir / "embedding_table.npy", table)

    # Token cache for every canonical question (truncated IDs + original lengths).
    qids = questions["qid"].to_numpy(dtype=np.int64)
    flat, offsets, orig = encode_many(tokenizer, questions["text"].tolist())
    cache = TokenCache(qids, flat, offsets, orig)
    cache.save(vdir / "token_cache.npz")

    # Unknown-token statistics per supervised partition and for query/train sets.
    split_of = pd.Series(assignments["split"].to_numpy(), index=assignments["qid"].to_numpy()).reindex(qids).to_numpy()
    seq_split = np.repeat(split_of, np.diff(offsets))
    unk_stats: dict[str, Any] = {}
    for split in ("train", "validation", "test"):
        mask = seq_split == split
        n_tok = int(mask.sum())
        n_unk = int((flat[mask] == UNK_ID).sum())
        unk_stats[split] = {"tokens": n_tok, "unk_tokens": n_unk, "unk_rate": n_unk / max(n_tok, 1)}
    empty = int((np.diff(offsets) == 0).sum())

    manifest = {
        "tokenizer": tokenizer.params(),
        "vocab_source": "questions appearing in train_pairs.csv (train partition, dev subset)",
        "vocab_order": "decreasing frequency, ties lexicographic; train tokens missing from GloVe map to <UNK>",
        "train_questions": int(train_qids.shape[0]),
        "train_token_types": int(len(counts)),
        "train_token_types_in_glove": int(len(in_glove)),
        "train_token_types_mapped_to_unk": int(len(counts) - len(in_glove)),
        "vocab_size": len(vocab),
        "embedding_dim": glove_dim,
        "unk_vector": f"numpy default_rng({UNK_SEED}).standard_normal * {UNK_STD}",
        "unk_stats_by_split": unk_stats,
        "questions_tokenized": int(qids.shape[0]),
        "questions_with_zero_tokens": empty,
        "truncated_questions": int((orig > max_length).sum()),
        "max_original_length": int(orig.max()) if orig.size else 0,
        "sha256": {
            "glove": sha256_file(glove_path),
            "vocab.json": sha256_file(vdir / "vocab.json"),
            "tokenizer.json": sha256_file(vdir / "tokenizer.json"),
            "embedding_table.npy": sha256_file(vdir / "embedding_table.npy"),
            "token_cache.npz": sha256_file(vdir / "token_cache.npz"),
        },
    }
    write_json(vdir / "vocab_manifest.json", manifest)
    if empty:
        log.warning("%d questions tokenize to zero tokens; they cannot be encoded.", empty)
    log.info("vocab: %d entries (%d train types, %d in GloVe)", len(vocab), len(counts), len(in_glove))
    return manifest


def load_table(vocab_dir: str | Path) -> np.ndarray:
    table = np.load(Path(vocab_dir) / "embedding_table.npy", allow_pickle=False)
    if table.dtype != np.float32 or table.ndim != 2:
        raise ValueError("embedding_table.npy must be a 2D float32 array.")
    if not np.isfinite(table).all():
        raise ValueError("embedding_table.npy contains non-finite values.")
    if np.any(table[0] != 0):
        raise ValueError("PAD row of the embedding table must be exactly zero.")
    return table
