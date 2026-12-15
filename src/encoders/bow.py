"""Bag-of-word-vectors baseline: mean of frozen GloVe vectors (PAD excluded, UNK included)."""

from __future__ import annotations

import torch

from src.encoders.base import SentenceEncoder
from src.encoders.pooling import pool


class BowEncoder(SentenceEncoder):
    family = "bow"
    supported_pooling = ("mean",)

    @property
    def output_dim(self) -> int:
        return self.word_dim

    def forward(self, token_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return pool(self.embedding(token_ids), valid_mask, "mean")
