"""Differentiable `SentenceEncoder` base class (training interface)."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from src.data.tokenizer import PAD_ID


class SentenceEncoder(nn.Module):
    """Maps (token_ids B x T long, valid_mask B x T bool) to raw sentence vectors B x d.

    Subclasses own a frozen GloVe embedding (`self.embedding`). Outputs are never
    L2-normalized here; normalization is a search-side decision.
    """

    family: str = "base"
    supported_pooling: tuple[str, ...] = ("mean",)

    def __init__(self, embedding_table: np.ndarray | torch.Tensor, pooling: str) -> None:
        super().__init__()
        if pooling not in self.supported_pooling:
            raise ValueError(
                f"Encoder {self.family!r} does not support pooling {pooling!r}; "
                f"supported: {self.supported_pooling}."
            )
        table = torch.as_tensor(np.asarray(embedding_table, dtype=np.float32))
        if table.ndim != 2:
            raise ValueError("embedding_table must be 2D (vocab x dim).")
        self.embedding = nn.Embedding.from_pretrained(table, freeze=True, padding_idx=PAD_ID)
        self.pooling = pooling
        self.word_dim = int(table.shape[1])

    @property
    def output_dim(self) -> int:  # pragma: no cover - overridden
        raise NotImplementedError

    def forward(self, token_ids: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        raise NotImplementedError

    def parameter_counts(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_emb = self.embedding.weight.numel()
        return {
            "total_including_frozen_embeddings": int(total),
            "total_excluding_frozen_embeddings": int(total - frozen_emb),
            "trainable": int(trainable),
            "frozen_embedding": int(frozen_emb),
        }

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """State dict without the frozen embedding table (restored from the vocab dir)."""
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if not k.startswith("embedding.")}
