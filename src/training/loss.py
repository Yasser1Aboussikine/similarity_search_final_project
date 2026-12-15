"""Margin contrastive loss on raw Euclidean distances (y=1 duplicate, y=0 non-duplicate).

L = mean_i [ y_i * D_i^2 + (1 - y_i) * max(0, m - D_i)^2 ],  D_i = ||z1_i - z2_i||_2
Always computed in float32 (also under autocast).
"""

from __future__ import annotations

import torch


def contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, labels: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    if z1.shape != z2.shape or z1.ndim != 2:
        raise ValueError(f"z1/z2 must share shape (B, d); got {tuple(z1.shape)} and {tuple(z2.shape)}.")
    y = labels.float().reshape(-1)
    if y.shape[0] != z1.shape[0]:
        raise ValueError("labels must have one entry per pair.")
    d = torch.linalg.vector_norm(z1.float() - z2.float(), dim=1)
    return (y * d.square() + (1 - y) * torch.relu(margin - d).square()).mean()
