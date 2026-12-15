"""Shared machinery for E1/E3/E4: frozen-checkpoint test evaluation with caching.

Per (variant, seed, condition) the test queries are retrieved against the fixed
development corpus with exact cosine search; per-query rows are cached under
`results/member1/per_query/` keyed by checkpoint ID so experiments never retrain
and never re-encode unnecessarily. Missing checkpoints are reported, not invented.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Paths, load_config
from src.encoders.inference import Encoder, load_encoder
from src.evaluation.encoder_eval import EvalData, encode_ids, exact_cosine_search, semantic_recall_at_k
from src.utils import read_json, save_npy, write_json

log = logging.getLogger(__name__)

LENGTH_BUCKETS = (("1-8", 1, 8), ("9-16", 9, 16), ("17-32", 17, 32), ("33+", 33, None))
SPLIT_SEED = 42
SEED_LEVEL_COLUMNS = [
    "experiment", "variant", "encoder", "pooling", "seed", "checkpoint_id", "corpus_size", "query_split",
    "condition", "length_bucket", "n_queries", "recall_at_10", "mean_search_ms", "mean_encode_ms",
    "train_seconds", "status",
]


def bucket_of(length: int) -> str:
    for name, lo, hi in LENGTH_BUCKETS:
        if length >= lo and (hi is None or length <= hi):
            return name
    raise ValueError(f"Length {length} has no bucket (must be >= 1).")


def shuffle_permutation(qid: int, n: int) -> np.ndarray:
    """Deterministic per-query permutation from split seed 42 and the 64-bit qid."""
    q = int(qid)
    rng = np.random.default_rng(np.random.SeedSequence([SPLIT_SEED, q & 0xFFFFFFFF, (q >> 32) & 0xFFFFFFFF]))
    return rng.permutation(n)


def shuffled_sequences(seqs: list[np.ndarray], qids: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Shuffle retained (truncated, unpadded) token sequences; flag unchanged results."""
    out, unchanged = [], []
    for seq, qid in zip(seqs, qids.tolist()):
        perm = shuffle_permutation(qid, len(seq))
        new = np.asarray(seq)[perm]
        out.append(new)
        unchanged.append(bool(np.array_equal(new, seq)))
    return out, np.asarray(unchanged)


def agg_std(values: np.ndarray) -> float:
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    return float(np.std(v, ddof=1)) if v.size >= 2 else float("nan")


class Evaluator:
    """Loads checkpoints and caches corpus vectors + per-query test results."""

    def __init__(self, root: str | Path = ".", config_dir: str | Path = "configs", device: str = "cpu",
                 corpus_size: int | None = None, split: str = "test", overrides: list[str] | None = None) -> None:
        self.root = Path(root)
        self.config_dir = Path(config_dir)
        self.device = device
        self.overrides = overrides or []
        base = load_config(self.config_dir / "base.yaml", overrides=self.overrides)
        self.paths = Paths(base, self.root)
        self.corpus_size = int(corpus_size or base["data"].get("corpus_size", 100_000))
        self.split = split
        self.threads = int(base.get("evaluation", {}).get("cpu_threads", 1))
        self.infer_bs = int(base.get("evaluation", {}).get("inference_batch_size", 256))
        self.data = EvalData.load(self.paths.artifacts, self.paths.vocab)
        self.query_ids = self.data.query_ids(split)
        self.corpus_ids = self.data.corpus_ids(self.corpus_size)
        self._corpus_cache: dict[tuple[str, int], tuple[str, np.ndarray]] = {}

    # -- checkpoints ------------------------------------------------------------
    def run_meta(self, variant: str, seed: int) -> dict[str, Any] | None:
        p = self.paths.run_dir(variant, seed) / "run_meta.json"
        return read_json(p) if p.exists() else None

    def available(self, variant: str, seed: int) -> bool:
        meta = self.run_meta(variant, seed)
        return bool(meta and meta.get("status") in ("complete", "budget_limited", "deterministic")
                    and (self.paths.run_dir(variant, seed) / "best.pt").exists())

    def encoder(self, variant: str, seed: int) -> Encoder:
        return load_encoder(self.paths.run_dir(variant, seed), device=self.device, batch_size=self.infer_bs, vocab_dir=self.paths.vocab)

    def corpus_vectors(self, variant: str, seed: int, enc: Encoder) -> np.ndarray:
        key = (variant, seed)
        ckpt = enc.metadata["checkpoint_id"]
        if key in self._corpus_cache and self._corpus_cache[key][0] == ckpt:
            return self._corpus_cache[key][1]
        vecs = self._from_export(variant, seed, ckpt)
        if vecs is None:
            vecs = encode_ids(enc, self.data.cache, self.corpus_ids)
        self._corpus_cache.clear()  # keep memory bounded: one corpus at a time
        self._corpus_cache[key] = (ckpt, vecs)
        return vecs

    def _from_export(self, variant: str, seed: int, ckpt: str) -> np.ndarray | None:
        d = self.paths.export_dir(variant, seed)
        if not (d / "metadata.json").exists():
            return None
        meta = read_json(d / "metadata.json")
        if meta.get("checkpoint_id") != ckpt:
            return None
        ids = np.load(d / "corpus_ids.npy", allow_pickle=False)
        if ids.shape[0] < self.corpus_size or not np.array_equal(ids[: self.corpus_size], self.corpus_ids):
            return None
        mm = np.load(d / "corpus_embeddings.npy", mmap_mode="r", allow_pickle=False)
        return np.ascontiguousarray(mm[: self.corpus_size])

    # -- per-query results ------------------------------------------------------
    def results(self, variant: str, seed: int, condition: str = "original") -> pd.DataFrame | None:
        """Per-query test recall for one variant/seed/condition, or None if missing."""
        if condition not in ("original", "shuffled"):
            raise ValueError(f"Unknown condition {condition!r}.")
        if not self.available(variant, seed):
            return None
        meta = self.run_meta(variant, seed)
        out_dir = self.paths.results / "per_query" / variant / f"seed_{seed}"
        cache_file = out_dir / f"{condition}_{self.split}_{self.corpus_size}.jsonl"
        info_file = out_dir / f"{condition}_{self.split}_{self.corpus_size}.json"
        if cache_file.exists() and info_file.exists():
            info = read_json(info_file)
            if info.get("checkpoint_id") == meta.get("checkpoint_id"):
                return pd.read_json(cache_file, lines=True)

        enc = self.encoder(variant, seed)
        corpus = self.corpus_vectors(variant, seed, enc)
        seqs = self.data.cache.sequences(self.query_ids)
        unchanged = np.zeros(len(seqs), dtype=bool)
        if condition == "shuffled":
            seqs, unchanged = shuffled_sequences(seqs, self.query_ids)
        t0 = time.perf_counter()
        qvec = enc.encode_token_ids(seqs)
        t1 = time.perf_counter()
        ids, _ = exact_cosine_search(corpus, self.corpus_ids, qvec, k=10, query_ids=self.query_ids, threads=self.threads)
        t2 = time.perf_counter()
        _, per_query = semantic_recall_at_k(self.query_ids, ids, self.data.ground_truth, k=10)
        if condition == "shuffled":
            sdir = self.paths.results / "shuffled" / variant / f"seed_{seed}"
            save_npy(sdir / "query_embeddings.npy", qvec)
            save_npy(sdir / "query_ids.npy", self.query_ids)
            write_json(sdir / "metadata.json", {
                "query_condition": "shuffled", "variant": variant, "seed": seed,
                "checkpoint_id": enc.metadata["checkpoint_id"], "query_split": self.split,
                "permutation_policy": "retained (truncated) token sequence permuted with SeedSequence([42, qid_low32, qid_high32])",
                "unchanged_permutations": int(unchanged.sum()), "corpus": "unchanged development corpus",
                "normalized": False,
            })
        df = pd.DataFrame({
            "experiment": "eval", "variant": variant, "seed": seed, "qid": self.query_ids,
            "original_length": self.data.cache.original_lengths(self.query_ids),
            "retained_length": self.data.cache.retained_lengths(self.query_ids),
            "condition": condition, "recall_at_10": per_query,
            "retrieved_ids": [json.dumps(r.tolist()) for r in ids],
            "unchanged_by_shuffle": unchanged,
        })
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_json(cache_file, orient="records", lines=True)
        write_json(info_file, {
            "checkpoint_id": meta.get("checkpoint_id"), "variant": variant, "seed": seed, "condition": condition,
            "split": self.split, "corpus_size": self.corpus_size, "n_queries": int(len(df)),
            "recall_at_10": float(per_query.mean()), "mean_encode_ms": (t1 - t0) * 1000 / len(df),
            "mean_search_ms": (t2 - t1) * 1000 / len(df), "device": self.device,
            "train_seconds": meta.get("train_seconds"), "status": meta.get("status"),
        })
        return df

    def seed_row(self, experiment: str, variant: str, seed: int, condition: str, bucket: str, df: pd.DataFrame | None) -> dict[str, Any]:
        meta = self.run_meta(variant, seed) or {}
        info_file = self.paths.results / "per_query" / variant / f"seed_{seed}" / f"{condition}_{self.split}_{self.corpus_size}.json"
        info = read_json(info_file) if info_file.exists() and df is not None else {}
        n = int(len(df)) if df is not None else 0
        return {
            "experiment": experiment, "variant": variant, "encoder": meta.get("encoder_type", variant.split("_")[0]),
            "pooling": meta.get("pooling"), "seed": seed, "checkpoint_id": meta.get("checkpoint_id"),
            "corpus_size": self.corpus_size, "query_split": self.split, "condition": condition,
            "length_bucket": bucket, "n_queries": n,
            "recall_at_10": float(df["recall_at_10"].mean()) if n else float("nan"),
            "mean_search_ms": info.get("mean_search_ms"), "mean_encode_ms": info.get("mean_encode_ms"),
            "train_seconds": meta.get("train_seconds"),
            "status": meta.get("status", "missing") if df is not None else "missing",
        }
