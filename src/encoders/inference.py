"""Checkpoint format and the loadable `Encoder.encode(texts)` inference adapter.

Checkpoint (`best.pt` / `latest.pt`, a plain dict loadable with weights_only=True):
    format_version, variant, encoder_type, pooling, output_dim, seed, config,
    model_state (without the frozen embedding table), fingerprints
    (vocab/tokenizer/table SHA-256, split identity), vocab_dir, training metadata,
    and in `latest.pt` also optimizer/RNG state for resume.
The frozen table, vocabulary and tokenizer are reloaded from `vocab_dir` and verified
against the stored fingerprints, so a checkpoint cannot be paired with another vocab.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src.data.dataset import pad_sequences
from src.data.glove import load_table
from src.data.tokenizer import Tokenizer
from src.encoders.base import SentenceEncoder
from src.encoders.factory import build_encoder
from src.utils import sha256_file, sha256_bytes

FORMAT_VERSION = 1


def vocab_fingerprints(vocab_dir: str | Path) -> dict[str, str]:
    d = Path(vocab_dir)
    return {
        "vocab_sha256": sha256_file(d / "vocab.json"),
        "tokenizer_sha256": sha256_file(d / "tokenizer.json"),
        "embedding_table_sha256": sha256_file(d / "embedding_table.npy"),
    }


def bow_checkpoint_id(fingerprints: dict[str, str]) -> str:
    """Stable identity for the deterministic BoW baseline (no trained weights)."""
    blob = "|".join(f"{k}={fingerprints[k]}" for k in sorted(fingerprints) if k.endswith("sha256")) + "|pooling=mean"
    return "sha256:" + sha256_bytes(blob.encode("utf-8"))


def state_fingerprint(state: dict[str, torch.Tensor]) -> str:
    """Deterministic SHA-256 over model weights (sorted keys, shapes, raw bytes)."""
    import hashlib

    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key].detach().cpu().contiguous()
        h.update(f"{key}|{tuple(t.shape)}|{t.dtype}|".encode("utf-8"))
        h.update(t.numpy().tobytes() if t.dtype != torch.bfloat16 else t.float().numpy().tobytes())
    return "sha256:" + h.hexdigest()


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> str:
    """Atomically save a checkpoint dict; return the SHA-256 of the written file."""
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(final.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, final)
    return sha256_file(final)


def read_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a trusted local checkpoint with restricted (weights-only) unpickling."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path} is not a format-{FORMAT_VERSION} encoder checkpoint.")
    return ckpt


def resolve_checkpoint_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_dir():
        p = p / "best.pt"
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    return p


class Encoder:
    """Inference adapter: owns a model, tokenizer, device and batch size."""

    def __init__(
        self,
        model: SentenceEncoder,
        tokenizer: Tokenizer,
        device: str | torch.device = "cpu",
        batch_size: int = 256,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.batch_size = int(batch_size)
        self.metadata = dict(metadata or {})

    @property
    def dim(self) -> int:
        return int(self.model.output_dim)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode raw texts to raw (unnormalized) float32 vectors in input order."""
        if not isinstance(texts, (list, tuple)):
            raise TypeError("encode() expects a list of strings.")
        seqs: list[list[int]] = []
        for i, t in enumerate(texts):
            if not isinstance(t, str):
                raise TypeError(f"texts[{i}] is {type(t).__name__}, expected str.")
            if not t.strip():
                raise ValueError(f"texts[{i}] is blank; cannot encode an empty question.")
            ids, _ = self.tokenizer.encode(t)
            if not ids:
                raise ValueError(f"texts[{i}] produced no tokens.")
            seqs.append(ids)
        return self.encode_token_ids(seqs)

    def encode_token_ids(self, seqs: Sequence[Sequence[int] | np.ndarray], progress: bool = False) -> np.ndarray:
        """Encode pre-tokenized (already truncated) ID sequences, preserving order.

        Sequences are length-sorted into batches for speed; right padding does not
        change outputs beyond floating-point tolerance, and order is restored.
        """
        n = len(seqs)
        out = np.empty((n, self.dim), dtype=np.float32)
        if n == 0:
            return out
        lengths = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=n)
        if (lengths == 0).any():
            raise ValueError("Cannot encode a zero-token sequence.")
        if lengths.max() > self.tokenizer.max_length:
            raise ValueError("Sequence longer than tokenizer.max_length; truncate first.")
        order = np.argsort(-lengths, kind="stable")
        was_training = self.model.training
        self.model.eval()
        iterator = range(0, n, self.batch_size)
        if progress:
            from tqdm import tqdm

            iterator = tqdm(iterator, total=(n + self.batch_size - 1) // self.batch_size, desc="encode", leave=False)
        try:
            with torch.inference_mode():
                for start in iterator:
                    idx = order[start : start + self.batch_size]
                    ids, mask = pad_sequences([seqs[i] for i in idx.tolist()])
                    z = self.model(ids.to(self.device), mask.to(self.device))
                    out[idx] = z.float().cpu().numpy()
        finally:
            self.model.train(was_training)
        return np.ascontiguousarray(out)


def load_encoder(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    batch_size: int = 256,
    vocab_dir: str | Path | None = None,
) -> Encoder:
    """Load a checkpoint (file or run directory) into an inference `Encoder`.

    Verifies encoder type/pooling/dimension and vocabulary/table/tokenizer
    fingerprints. Works on CPU even if the checkpoint was trained on GPU.
    """
    path = resolve_checkpoint_path(checkpoint_path)
    ckpt = read_checkpoint(path, map_location="cpu")
    if vocab_dir is not None:
        vdir = Path(vocab_dir)
    elif Path(ckpt["vocab_dir"]).exists():
        vdir = Path(ckpt["vocab_dir"])
    else:
        # Moved checkout: resolve the stored project-relative path from this package.
        vdir = Path(__file__).resolve().parents[2] / ckpt.get("vocab_dir_relative", "data/processed/vocab")
    current = vocab_fingerprints(vdir)
    stored = ckpt["fingerprints"]
    for key, val in current.items():
        if stored.get(key) != val:
            raise ValueError(
                f"Checkpoint {path} was built with a different {key} "
                f"({stored.get(key)} vs current {val}); refusing to load."
            )
    tokenizer = Tokenizer.load(vdir)
    table = load_table(vdir)
    cfg = ckpt["config"]
    model = build_encoder(cfg, table)
    if (model.family, model.pooling, model.output_dim) != (ckpt["encoder_type"], ckpt["pooling"], ckpt["output_dim"]):
        raise ValueError(
            f"Checkpoint metadata {(ckpt['encoder_type'], ckpt['pooling'], ckpt['output_dim'])} does not match "
            f"the rebuilt encoder {(model.family, model.pooling, model.output_dim)}."
        )
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    missing = [m for m in missing if not m.startswith("embedding.")]
    if missing or unexpected:
        raise ValueError(f"State dict mismatch: missing={missing}, unexpected={list(unexpected)}")
    meta = {
        "checkpoint_path": path.as_posix(),
        "checkpoint_id": ckpt.get("checkpoint_id"),
        "variant": ckpt["variant"],
        "encoder_type": ckpt["encoder_type"],
        "pooling": ckpt["pooling"],
        "seed": ckpt.get("seed"),
        "fingerprints": stored,
        "vocab_dir": vdir.as_posix(),
    }
    return Encoder(model, tokenizer, device=device, batch_size=batch_size, metadata=meta)
