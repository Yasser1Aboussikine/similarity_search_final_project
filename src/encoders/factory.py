"""Single factory for all five encoder families and their pooling variants."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.encoders.base import SentenceEncoder
from src.encoders.bow import BowEncoder
from src.encoders.recurrent import RecurrentEncoder
from src.encoders.transformer import TransformerEncoder

ENCODER_TYPES = ("bow", "rnn", "lstm", "gru", "transformer")


def _encoder_section(config: dict[str, Any]) -> dict[str, Any]:
    return config["encoder"] if isinstance(config.get("encoder"), dict) else config


def build_encoder(config: dict[str, Any], embedding_table: np.ndarray | torch.Tensor) -> SentenceEncoder:
    """Build one `SentenceEncoder` from a full config (or its `encoder` section).

    Output dimension is inferred (300 for BoW, `hidden_dim` for neural encoders);
    an explicit `encoder.output_dim` is only a validation check.
    """
    enc = _encoder_section(config)
    kind = str(enc.get("type", "")).strip().lower()
    pooling = str(enc.get("pooling", "mean")).strip().lower()
    if kind not in ENCODER_TYPES:
        raise ValueError(f"Unsupported encoder.type {kind!r}; expected one of {ENCODER_TYPES}.")
    if not bool(enc.get("freeze_word_embeddings", True)):
        raise ValueError("Word embeddings must stay frozen (encoder.freeze_word_embeddings: true).")
    table_dim = int(np.asarray(embedding_table).shape[1]) if not isinstance(embedding_table, torch.Tensor) else int(embedding_table.shape[1])
    word_dim = int(enc.get("word_embedding_dim", table_dim))
    if word_dim != table_dim:
        raise ValueError(f"encoder.word_embedding_dim={word_dim} contradicts embedding table dim {table_dim}.")

    max_len = 64
    if isinstance(config.get("text"), dict):
        max_len = int(config["text"].get("max_length", 64))

    if kind == "bow":
        if pooling != "mean":
            raise ValueError(f"BoW supports mean pooling only, got {pooling!r}.")
        model: SentenceEncoder = BowEncoder(embedding_table, pooling="mean")
    elif kind in ("rnn", "lstm", "gru"):
        layers = int(enc.get("recurrent_layers", 1))
        model = RecurrentEncoder(
            kind, embedding_table, pooling=pooling,
            hidden_dim=int(enc.get("hidden_dim", 256)), num_layers=layers,
        )
    else:
        model = TransformerEncoder(
            embedding_table,
            pooling=pooling,
            d_model=int(enc.get("hidden_dim", 256)),
            num_layers=int(enc.get("transformer_layers", 2)),
            nhead=int(enc.get("attention_heads", 4)),
            dim_feedforward=int(enc.get("feedforward_dim", 512)),
            dropout=float(enc.get("dropout", 0.1)),
            max_len=max_len,
        )

    expected = enc.get("output_dim")
    if expected is not None and int(expected) != model.output_dim:
        raise ValueError(
            f"encoder.output_dim={expected} contradicts the inferred dimension {model.output_dim} "
            f"for {kind!r}; no projection is added to force it."
        )
    return model
