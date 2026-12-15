"""Shared unidirectional single-layer RNN / LSTM / GRU encoder with packed sequences."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.encoders.base import SentenceEncoder
from src.encoders.pooling import check_mask, pool

_CELLS = {"rnn", "lstm", "gru"}


class RecurrentEncoder(SentenceEncoder):
    supported_pooling = ("mean", "last", "max")

    def __init__(
        self,
        kind: str,
        embedding_table: np.ndarray | torch.Tensor,
        pooling: str = "mean",
        hidden_dim: int = 256,
        num_layers: int = 1,
    ) -> None:
        if kind not in _CELLS:
            raise ValueError(f"Unknown recurrent kind {kind!r}; expected one of {sorted(_CELLS)}.")
        self.family = kind
        super().__init__(embedding_table, pooling)
        common = dict(
            input_size=self.word_dim,
            hidden_size=int(hidden_dim),
            num_layers=int(num_layers),
            batch_first=True,
            bidirectional=False,
        )
        if kind == "rnn":
            self.recurrent: nn.Module = nn.RNN(nonlinearity="tanh", **common)
        elif kind == "lstm":
            self.recurrent = nn.LSTM(**common)
        else:
            self.recurrent = nn.GRU(**common)
        self.hidden_dim = int(hidden_dim)

    @property
    def output_dim(self) -> int:
        return self.hidden_dim

    def forward(self, token_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        lengths = check_mask(valid_mask)
        embedded = self.embedding(token_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_output, _ = self.recurrent(packed)
        hidden, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True, total_length=token_ids.size(1)
        )
        # `last` = last valid hidden output (not padded timestep, not LSTM cell state).
        return pool(hidden, valid_mask, self.pooling)
