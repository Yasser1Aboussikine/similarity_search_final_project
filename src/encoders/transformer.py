"""Lightweight encoder-only Transformer over frozen GloVe inputs (no BERT, no causal mask)."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from src.encoders.base import SentenceEncoder
from src.encoders.pooling import check_mask, pool


def sinusoidal_encoding(max_len: int, dim: int) -> torch.Tensor:
    position = torch.arange(max_len, dtype=torch.float32)[:, None]
    div = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    pe = torch.zeros(max_len, dim)
    pe[:, 0::2] = torch.sin(position * div)
    pe[:, 1::2] = torch.cos(position * div[: dim // 2])
    return pe[None]  # 1 x max_len x dim


class TransformerEncoder(SentenceEncoder):
    family = "transformer"
    supported_pooling = ("mean", "last", "max")

    def __init__(
        self,
        embedding_table: np.ndarray | torch.Tensor,
        pooling: str = "mean",
        d_model: int = 256,
        num_layers: int = 2,
        nhead: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_len: int = 64,
    ) -> None:
        super().__init__(embedding_table, pooling)
        if d_model % nhead:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead}).")
        self.d_model = int(d_model)
        self.max_len = int(max_len)
        self.projection = nn.Linear(self.word_dim, self.d_model)
        self.register_buffer("positional_encoding", sinusoidal_encoding(self.max_len, self.d_model), persistent=False)
        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(nhead),
            dim_feedforward=int(dim_feedforward),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        # Nested tensors disabled: padded and unpadded batches follow the same code path.
        self.transformer = nn.TransformerEncoder(layer, num_layers=int(num_layers), enable_nested_tensor=False)
        self._init_weights()

    def _init_weights(self) -> None:
        """Independent seeded init per layer (TransformerEncoder deep-copies its layer)."""
        nn.init.xavier_uniform_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        for module in self.transformer.modules():
            if isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for name, param in self.transformer.named_parameters():
            if "norm" in name:
                continue
            if param.ndim > 1:
                nn.init.xavier_uniform_(param)
            else:
                nn.init.zeros_(param)

    @property
    def output_dim(self) -> int:
        return self.d_model

    def forward(self, token_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        check_mask(valid_mask)
        if token_ids.shape[1] > self.max_len:
            raise ValueError(f"Sequence length {token_ids.shape[1]} exceeds positional range {self.max_len}.")
        x = self.projection(self.embedding(token_ids))
        x = x + self.positional_encoding[:, : x.shape[1], :]
        # src_key_padding_mask: True = ignore, so invert the validity mask.
        hidden = self.transformer(x, src_key_padding_mask=~valid_mask)
        return pool(hidden, valid_mask, self.pooling)
