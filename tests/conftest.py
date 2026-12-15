"""Shared CPU fixtures: a prepared synthetic QQP environment and a tiny embedding table."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

CONFIGS = Path(__file__).resolve().parent.parent / "configs"

logging.getLogger("faiss").setLevel(logging.WARNING)


@pytest.fixture(scope="session")
def smoke_env(tmp_path_factory):
    """Synthetic fixture after prepare-data + prepare-vocab (no training)."""
    from src.cli import prepare_data, prepare_vocab
    from src.config import load_config
    from src.smoke import make_fixture, smoke_overrides

    root = tmp_path_factory.mktemp("m1env")
    make_fixture(root / "raw")
    overrides = smoke_overrides(root)
    base = load_config(CONFIGS / "base.yaml", overrides=overrides)
    manifest = prepare_data(base, root)
    vocab = prepare_vocab(base, root)
    return {"root": root, "overrides": overrides, "base": base, "manifest": manifest, "vocab": vocab}


@pytest.fixture(scope="session")
def variant_cfg(smoke_env):
    from src.config import load_config

    def make(variant: str, seed: int = 42, extra: list[str] | None = None):
        return load_config(CONFIGS / f"{variant}.yaml", overrides=smoke_env["overrides"] + (extra or []), seed=seed)

    return make


@pytest.fixture(scope="session")
def trained_env(smoke_env, variant_cfg):
    """BoW reference + a briefly trained LSTM (seed 42) in the synthetic environment."""
    from src.training.trainer import train_variant

    metas = {v: train_variant(variant_cfg(v), smoke_env["root"], device="cpu") for v in ("bow", "lstm")}
    return {**smoke_env, "metas": metas}


@pytest.fixture()
def table():
    rng = np.random.default_rng(0)
    t = rng.standard_normal((50, 300)).astype(np.float32)
    t[0] = 0.0
    return t


def make_batch(seqs):
    from src.data.dataset import pad_sequences

    return pad_sequences([np.asarray(s) for s in seqs])
