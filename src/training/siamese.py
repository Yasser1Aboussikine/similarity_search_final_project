"""Siamese wrapper: both questions go through the *same* encoder instance."""

from __future__ import annotations

import torch
from torch import nn

from src.encoders.base import SentenceEncoder


class SiameseEncoder(nn.Module):
    def __init__(self, encoder: SentenceEncoder) -> None:
        super().__init__()
        self.encoder = encoder

    def forward(
        self,
        ids1: torch.Tensor,
        mask1: torch.Tensor,
        ids2: torch.Tensor,
        mask2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z1 = self.encoder(ids1, mask1)
        z2 = self.encoder(ids2, mask2)
        return z1, z2
