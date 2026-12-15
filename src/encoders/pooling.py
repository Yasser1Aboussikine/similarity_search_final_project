"""Masked pooling over token states (right-padding contract)."""

from __future__ import annotations

import torch

POOLING_MODES = ("mean", "last", "max")


def check_mask(valid_mask: torch.Tensor) -> torch.Tensor:
    if valid_mask.dtype != torch.bool or valid_mask.ndim != 2:
        raise ValueError("valid_mask must be a 2D bool tensor (True = real token).")
    lengths = valid_mask.sum(dim=1)
    if (lengths == 0).any():
        raise ValueError("all-padding sequence")
    return lengths


def pool(h: torch.Tensor, mask: torch.Tensor, mode: str) -> torch.Tensor:
    """Pool B x T x H states to B x H using only valid positions."""
    lengths = check_mask(mask)
    if mode == "mean":
        valid = h.masked_fill(~mask[..., None], 0)
        return valid.sum(dim=1) / lengths[:, None].to(h.dtype)
    if mode == "max":
        return h.masked_fill(~mask[..., None], float("-inf")).amax(dim=1)
    if mode == "last":
        row = torch.arange(h.shape[0], device=h.device)
        return h[row, lengths - 1]
    raise ValueError(f"unsupported pooling: {mode}")
