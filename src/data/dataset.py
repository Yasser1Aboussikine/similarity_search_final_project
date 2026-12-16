"""Pair and text batching with right padding and boolean validity masks.

Tensor contract: token IDs B x T (long), valid mask B x T (bool, True = real token),
pair label B (float32 0/1). T is the longest sequence in the batch (<= max_length).
Each side of a pair batch is padded independently.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.tokenizer import PAD_ID, TokenCache


def pad_sequences(seqs: Sequence[np.ndarray] | Sequence[list[int]], max_length: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Right-pad token ID sequences; reject empty (all-padding) inputs."""
    if len(seqs) == 0:
        raise ValueError("Cannot pad an empty batch.")
    lengths = [len(s) for s in seqs]
    if min(lengths) == 0:
        raise ValueError("All-padding (zero-token) sequence in batch.")
    width = max(lengths)
    if max_length is not None and width > max_length:
        raise ValueError(f"Sequence length {width} exceeds max_length {max_length}; truncate first.")
    ids = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.as_tensor(np.asarray(s, dtype=np.int64))
    mask = torch.arange(width)[None, :] < torch.as_tensor(lengths)[:, None]
    return ids, mask


class PairDataset(Dataset):
    """Labeled question pairs served from the token cache."""

    def __init__(self, pairs: pd.DataFrame, cache: TokenCache) -> None:
        self.q1 = pairs["qid1"].to_numpy(dtype=np.int64)
        self.q2 = pairs["qid2"].to_numpy(dtype=np.int64)
        self.labels = pairs["is_duplicate"].to_numpy(dtype=np.float32)
        if not np.isin(self.labels, (0.0, 1.0)).all():
            raise ValueError("Pair labels must be 0 or 1.")
        self.seq1 = cache.sequences(self.q1)
        self.seq2 = cache.sequences(self.q2)

    def __len__(self) -> int:
        return self.labels.shape[0]

    def __getitem__(self, idx: int) -> tuple[np.ndarray, np.ndarray, float]:
        return self.seq1[idx], self.seq2[idx], float(self.labels[idx])


def collate_pairs(batch: list[tuple[np.ndarray, np.ndarray, float]]) -> dict[str, torch.Tensor]:
    ids1, mask1 = pad_sequences([b[0] for b in batch])
    ids2, mask2 = pad_sequences([b[1] for b in batch])
    labels = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    return {"ids1": ids1, "mask1": mask1, "ids2": ids2, "mask2": mask2, "labels": labels}
