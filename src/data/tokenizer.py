"""Shared deterministic word-level tokenizer and vocabulary.

Normalization: Unicode NFC, collapse whitespace, lowercase. Before splitting, the
typographic apostrophe ’ is folded to ' (GloVe uses the ASCII one).

Contractions and possessives are split the way GloVe 6B's own corpus was tokenized,
because GloVe has the pieces but not the whole forms ("don't", "what's" and "i'm"
are absent, while "do", "n't", "what", "'s" and "'m" are present):
  "don't" -> ["do", "n't"], "can't" -> ["ca", "n't"], "won't" -> ["wo", "n't"],
  "what's" -> ["what", "'s"], "india's" -> ["india", "'s"], "i'm" -> ["i", "'m"],
  and likewise "'re", "'ve", "'ll", "'d".
Other internal apostrophes keep the word whole ("o'neill", "rock'n'roll").
The negation survives as its own token "n't", which has a GloVe vector.

Remaining rules: a token is a run of word characters, or a single non-space,
non-word character (punctuation is its own token, e.g. "?"). Digits and underscores
are word characters, so "3.5" -> ["3", ".", "5"] and "snake_case" stays one token.
Truncation keeps the first `max_length` tokens; full lengths are kept for E3.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable

import numpy as np

_CLITIC = r"(?:s|m|re|ve|ll|d)\b"
TOKEN_PATTERN = (
    r"\w+?(?=n't\b)"  # stem before a negation clitic: "do" in "don't", "ca" in "can't"
    r"|n't\b"  # the negation clitic itself
    rf"|'{_CLITIC}"  # 's 'm 're 've 'll 'd
    rf"|\w+(?:'(?!{_CLITIC})\w+)*"  # word, keeping non-clitic apostrophes: "o'neill"
    r"|[^\w\s]"  # any other single symbol
)
_TOKEN_RE = re.compile(TOKEN_PATTERN)

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_ID = 0
UNK_ID = 1


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split()).lower()


def tokenize(text: str) -> list[str]:
    """Full (untruncated) token list for one text."""
    return _TOKEN_RE.findall(normalize(text).replace("’", "'"))


class Tokenizer:
    """Tokenizer + vocabulary lookup with fixed PAD/UNK IDs."""

    def __init__(self, vocab: list[str], max_length: int = 64) -> None:
        if len(vocab) < 2 or vocab[PAD_ID] != PAD_TOKEN or vocab[UNK_ID] != UNK_TOKEN:
            raise ValueError("Vocabulary must start with <PAD>, <UNK>.")
        if len(set(vocab)) != len(vocab):
            raise ValueError("Vocabulary contains duplicate tokens.")
        if max_length < 1:
            raise ValueError("max_length must be >= 1.")
        self.vocab = list(vocab)
        self.index = {tok: i for i, tok in enumerate(self.vocab)}
        self.max_length = int(max_length)

    def __len__(self) -> int:
        return len(self.vocab)

    def ids_for_tokens(self, tokens: Iterable[str]) -> list[int]:
        get = self.index.get
        return [get(t, UNK_ID) for t in tokens]

    def encode(self, text: str) -> tuple[list[int], int]:
        """Return (truncated token IDs, original token length before truncation)."""
        toks = tokenize(text)
        return self.ids_for_tokens(toks[: self.max_length]), len(toks)

    def params(self) -> dict:
        return {
            "pattern": TOKEN_PATTERN,
            "normalization": "NFC + collapse whitespace + lowercase + fold ’ to '",
            "contractions": "split GloVe-style: n't 's 'm 're 've 'll 'd",
            "max_length": self.max_length,
            "pad_token": PAD_TOKEN,
            "pad_id": PAD_ID,
            "unk_token": UNK_TOKEN,
            "unk_id": UNK_ID,
            "truncation": "keep first max_length tokens",
            "padding": "right",
        }

    def save(self, directory: str | Path) -> None:
        from src.utils import write_json

        d = Path(directory)
        write_json(d / "vocab.json", self.vocab, indent=None)
        write_json(d / "tokenizer.json", self.params())

    @classmethod
    def load(cls, directory: str | Path) -> "Tokenizer":
        d = Path(directory)
        with (d / "vocab.json").open(encoding="utf-8") as fh:
            vocab = json.load(fh)
        with (d / "tokenizer.json").open(encoding="utf-8") as fh:
            params = json.load(fh)
        if params.get("pattern") != TOKEN_PATTERN:
            raise ValueError("Saved tokenizer pattern differs from the current tokenizer.")
        return cls(vocab, max_length=int(params["max_length"]))


def encode_many(tokenizer: Tokenizer, texts: Iterable[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode texts into a flat ragged layout: (flat_ids int32, offsets int64, orig_lengths int32)."""
    flat: list[int] = []
    offsets = [0]
    lengths: list[int] = []
    for text in texts:
        ids, n = tokenizer.encode(text)
        flat.extend(ids)
        offsets.append(len(flat))
        lengths.append(n)
    return (
        np.asarray(flat, dtype=np.int32),
        np.asarray(offsets, dtype=np.int64),
        np.asarray(lengths, dtype=np.int32),
    )


class TokenCache:
    """Ragged token-ID cache keyed by canonical qid (truncated IDs + original lengths)."""

    def __init__(self, qids: np.ndarray, flat: np.ndarray, offsets: np.ndarray, orig_lengths: np.ndarray) -> None:
        self.qids = np.asarray(qids, dtype=np.int64)
        self.flat = np.asarray(flat, dtype=np.int32)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.orig_lengths = np.asarray(orig_lengths, dtype=np.int32)
        if not np.all(self.qids[1:] > self.qids[:-1]):
            raise ValueError("TokenCache qids must be sorted and unique.")
        if self.offsets.shape[0] != self.qids.shape[0] + 1:
            raise ValueError("TokenCache offsets misaligned with qids.")

    def rows(self, qids: np.ndarray) -> np.ndarray:
        q = np.asarray(qids, dtype=np.int64)
        pos = np.searchsorted(self.qids, q)
        bad = (pos >= self.qids.shape[0]) | (self.qids[np.minimum(pos, self.qids.shape[0] - 1)] != q)
        if bad.any():
            raise KeyError(f"{int(bad.sum())} qids missing from token cache, e.g. {q[bad][:5].tolist()}")
        return pos

    def get(self, qid: int) -> np.ndarray:
        r = int(self.rows(np.array([qid]))[0])
        return self.flat[self.offsets[r] : self.offsets[r + 1]]

    def sequences(self, qids: np.ndarray) -> list[np.ndarray]:
        rows = self.rows(qids)
        return [self.flat[self.offsets[r] : self.offsets[r + 1]] for r in rows.tolist()]

    def retained_lengths(self, qids: np.ndarray) -> np.ndarray:
        rows = self.rows(qids)
        return (self.offsets[rows + 1] - self.offsets[rows]).astype(np.int32)

    def original_lengths(self, qids: np.ndarray) -> np.ndarray:
        return self.orig_lengths[self.rows(qids)]

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp.npz")
        np.savez(tmp, qids=self.qids, flat=self.flat, offsets=self.offsets, orig_lengths=self.orig_lengths)
        tmp.replace(p)

    @classmethod
    def load(cls, path: str | Path) -> "TokenCache":
        with np.load(path, allow_pickle=False) as z:
            return cls(z["qids"], z["flat"], z["offsets"], z["orig_lengths"])
