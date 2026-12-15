"""Frozen embedding export for Member 2 and export validation.

Layout: artifacts/embeddings/<variant>/seed_<seed>/
    corpus_embeddings.npy  (N, d) float32 C-contiguous, raw (unnormalized)
    corpus_ids.npy         (N,)   int64, exactly subsets/corpus_<N>.npy in order
    query_embeddings.npy   (Q, d) float32, all validation + test queries (queries.csv order)
    query_ids.npy          (Q,)   int64
    metadata.json          shared schema + provenance

Vectors are written through `open_memmap` into a staging sibling directory,
validated in bounded chunks and spot-checked against direct text inference, then
published with an atomic rename. Existing exports are never overwritten unless
`replace=True` (old directory moved aside first, removed after a successful publish).
BoW is deterministic: other seeds hard-link the seed_42 arrays when possible.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.format import open_memmap

from src.config import Paths, variant_name
from src.encoders.inference import Encoder, load_encoder
from src.evaluation.encoder_eval import NEAR_ZERO_NORM, EvalData
from src.utils import environment_info, git_commit, id_order_fingerprint, id_set_fingerprint, read_json, sha256_file, write_json

log = logging.getLogger(__name__)

EXPORT_FILES = ("corpus_embeddings.npy", "corpus_ids.npy", "query_embeddings.npy", "query_ids.npy", "metadata.json")
REQUIRED_METADATA = (
    "source", "encoder", "pooling", "seed", "checkpoint_id", "dimension", "dtype", "normalized",
    "corpus_size", "query_count", "corpus_id_set_id", "query_split_id",
)
FINISHED = ("complete", "budget_limited", "deterministic")


class ExportError(RuntimeError):
    pass


def _write_matrix(path: Path, encoder: Encoder, data: EvalData, ids: np.ndarray, chunk: int, progress: bool) -> None:
    mm = open_memmap(path, mode="w+", dtype=np.float32, shape=(ids.shape[0], encoder.dim))
    try:
        for start in range(0, ids.shape[0], chunk):
            part = ids[start : start + chunk]
            mm[start : start + part.shape[0]] = encoder.encode_token_ids(data.cache.sequences(part))
            if progress:
                log.info("  %s: %d / %d", path.name, start + part.shape[0], ids.shape[0])
        mm.flush()
    finally:
        del mm


def check_matrix(path: Path, n: int, d: int, chunk: int = 50_000) -> dict[str, float]:
    """Verify shape/dtype/layout, finiteness and nonzero norms in bounded chunks."""
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.shape != (n, d) or arr.dtype != np.float32 or not arr.flags["C_CONTIGUOUS"]:
        raise ExportError(f"{path.name}: got shape={arr.shape} dtype={arr.dtype} C={arr.flags['C_CONTIGUOUS']}, expected ({n},{d}) float32 C-contiguous.")
    nmin, nmax, nsum = np.inf, 0.0, 0.0
    for start in range(0, n, chunk):
        block = np.asarray(arr[start : start + chunk])
        if not np.isfinite(block).all():
            raise ExportError(f"{path.name}: non-finite values in rows {start}..{start + block.shape[0]}.")
        norms = np.linalg.norm(block.astype(np.float64), axis=1)
        if (norms <= NEAR_ZERO_NORM).any():
            bad = start + np.flatnonzero(norms <= NEAR_ZERO_NORM)[:5]
            raise ExportError(f"{path.name}: near-zero-norm rows {bad.tolist()}.")
        nmin, nmax, nsum = min(nmin, norms.min()), max(nmax, norms.max()), nsum + norms.sum()
    return {"norm_min": float(nmin), "norm_max": float(nmax), "norm_mean": float(nsum / max(n, 1))}


def _publish(staging: Path, target: Path, replace: bool) -> None:
    if target.exists():
        if not replace:
            raise ExportError(f"{target} already exists; pass replace=True (--replace) to supersede it.")
        backup = target.with_name(f"{target.name}.replaced-{time.strftime('%Y%m%d-%H%M%S')}")
        os.replace(target, backup)
        os.replace(staging, target)
        shutil.rmtree(backup)
    else:
        os.replace(staging, target)


def export_variant(
    cfg: dict[str, Any],
    root: str | Path = ".",
    device: str = "cpu",
    corpus_size: int | None = None,
    replace: bool = False,
    spot_checks: int = 32,
    chunk: int = 20_000,
    progress: bool = False,
) -> dict[str, Any]:
    paths = Paths(cfg, root)
    variant = variant_name(cfg)
    seed = int(cfg["seed"])
    size = int(corpus_size if corpus_size is not None else cfg["data"].get("corpus_size", 100_000))
    run_dir = paths.run_dir(variant, seed)
    meta_path = run_dir / "run_meta.json"
    if not meta_path.exists():
        raise ExportError(f"No run metadata at {meta_path}; train (or reference BoW) first.")
    run_meta = read_json(meta_path)
    if run_meta.get("status") not in FINISHED:
        raise ExportError(f"Run {run_dir} has status {run_meta.get('status')!r}; refusing to export unselected weights.")

    target = paths.export_dir(variant, seed)
    if target.exists() and not replace:
        raise ExportError(f"{target} already exists; pass --replace to supersede it.")
    infer_bs = int(cfg.get("evaluation", {}).get("inference_batch_size", 256))
    encoder = load_encoder(run_dir, device=device, batch_size=infer_bs, vocab_dir=paths.vocab)
    data = EvalData.load(paths.artifacts, paths.vocab)
    split_manifest = read_json(paths.processed / "split_manifest.json")

    corpus_ids = data.corpus_ids(size)
    query_ids = data.query_ids("all")  # validation + test, queries.csv order
    staging = target.parent / f".staging-{target.name}-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    t0 = time.perf_counter()
    try:
        reused = _try_reuse_bow(paths, variant, seed, size, encoder, staging)
        if not reused:
            _write_matrix(staging / "corpus_embeddings.npy", encoder, data, corpus_ids, chunk, progress)
            _write_matrix(staging / "query_embeddings.npy", encoder, data, query_ids, chunk, progress)
            np.save(staging / "corpus_ids.npy", corpus_ids.astype(np.int64), allow_pickle=False)
            np.save(staging / "query_ids.npy", query_ids.astype(np.int64), allow_pickle=False)
        encode_seconds = time.perf_counter() - t0

        corpus_stats = check_matrix(staging / "corpus_embeddings.npy", corpus_ids.shape[0], encoder.dim)
        query_stats = check_matrix(staging / "query_embeddings.npy", query_ids.shape[0], encoder.dim)
        for name, expected in (("corpus_ids.npy", corpus_ids), ("query_ids.npy", query_ids)):
            got = np.load(staging / name, allow_pickle=False)
            if got.dtype != np.int64 or not np.array_equal(got, expected):
                raise ExportError(f"{name} does not match the shared manifest order.")

        # Spot-check stored rows against direct inference from the shared text files.
        corpus_text = pd.read_csv(paths.artifacts / "corpus.csv", dtype={"qid": np.int64, "text": str}, keep_default_na=False)
        text_of = pd.Series(corpus_text["text"].to_numpy(), index=corpus_text["qid"].to_numpy())
        rng = np.random.default_rng(seed)
        rows = np.sort(rng.choice(corpus_ids.shape[0], size=min(spot_checks, corpus_ids.shape[0]), replace=False))
        stored = np.load(staging / "corpus_embeddings.npy", mmap_mode="r")[rows]
        direct = encoder.encode(text_of.reindex(corpus_ids[rows]).tolist())
        max_err = float(np.max(np.abs(stored - direct)))
        if not np.allclose(stored, direct, rtol=1e-4, atol=1e-4):
            raise ExportError(f"Spot-check mismatch between stored rows and direct inference (max abs err {max_err:.2e}).")

        files_sha = {f: sha256_file(staging / f) for f in EXPORT_FILES if f != "metadata.json"}
        fp = split_manifest["fingerprints"]
        metadata = {
            "source": split_manifest.get("source", "qqp"),
            "encoder": variant,
            "encoder_family": encoder.metadata["encoder_type"],
            "pooling": encoder.metadata["pooling"],
            "seed": seed,
            "checkpoint_id": encoder.metadata["checkpoint_id"],
            "checkpoint": encoder.metadata["checkpoint_id"],
            "dimension": int(encoder.dim),
            "dtype": "float32",
            "normalized": False,
            "corpus_size": int(corpus_ids.shape[0]),
            "query_count": int(query_ids.shape[0]),
            "corpus_id_set_id": id_set_fingerprint(corpus_ids),
            "query_split_id": fp["query_split_id"],
            "corpus_order_id": id_order_fingerprint(corpus_ids),
            "full_corpus_id_set_id": fp["corpus_id_set_id"],
            "vocabulary_sha256": encoder.metadata["fingerprints"]["vocab_sha256"],
            "embedding_table_sha256": encoder.metadata["fingerprints"]["embedding_table_sha256"],
            "tokenizer_sha256": encoder.metadata["fingerprints"]["tokenizer_sha256"],
            "glove_sha256": read_json(paths.vocab / "vocab_manifest.json")["sha256"]["glove"],
            "corpus_text_sha256": fp["files_sha256"]["corpus.csv"],
            "ground_truth_sha256": fp["files_sha256"]["ground_truth.json"],
            "export_batch_size": infer_bs,
            "device": str(encoder.device),
            "run_status": run_meta.get("status"),
            "deterministic_copy_of": "seed_42" if reused else None,
            "norm_stats": {"corpus": corpus_stats, "queries": query_stats},
            "spot_check_max_abs_error": max_err,
            "encode_seconds": encode_seconds,
            "files_sha256": files_sha,
            "git_commit": git_commit(root),
            "environment": environment_info(),
            "resolved_config": cfg,
        }
        write_json(staging / "metadata.json", metadata)
        _publish(staging, target, replace)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    log.info("exported %s seed %d: N=%d Q=%d d=%d -> %s", variant, seed, corpus_ids.shape[0], query_ids.shape[0], encoder.dim, target)
    return metadata


def _try_reuse_bow(paths: Paths, variant: str, seed: int, size: int, encoder: Encoder, staging: Path) -> bool:
    """For deterministic BoW seeds != 42, hard-link (or copy) the seed_42 arrays."""
    if encoder.metadata["encoder_type"] != "bow" or seed == 42:
        return False
    src = paths.export_dir(variant, 42)
    if not (src / "metadata.json").exists():
        return False
    src_meta = read_json(src / "metadata.json")
    if src_meta.get("checkpoint_id") != encoder.metadata["checkpoint_id"] or src_meta.get("corpus_size") != size:
        return False
    for name in EXPORT_FILES[:-1]:
        try:
            os.link(src / name, staging / name)
        except OSError:
            shutil.copy2(src / name, staging / name)
    return True


def validate_export(path: str | Path, artifacts_dir: str | Path | None = None) -> dict[str, Any]:
    """Check an export directory against the shared contract; raise ExportError on failure."""
    d = Path(path)
    missing = [f for f in EXPORT_FILES if not (d / f).exists()]
    if missing:
        raise ExportError(f"{d} is missing {missing}.")
    meta = read_json(d / "metadata.json")
    absent = [k for k in REQUIRED_METADATA if k not in meta]
    if absent:
        raise ExportError(f"metadata.json lacks required keys {absent}.")
    if meta["normalized"] is not False or meta["dtype"] != "float32":
        raise ExportError("Exports must be raw float32 vectors (normalized: false).")
    cids = np.load(d / "corpus_ids.npy", allow_pickle=False)
    qids = np.load(d / "query_ids.npy", allow_pickle=False)
    for name, ids in (("corpus_ids", cids), ("query_ids", qids)):
        if ids.dtype != np.int64 or ids.ndim != 1 or (ids < 0).any() or np.unique(ids).shape[0] != ids.shape[0]:
            raise ExportError(f"{name}.npy must be unique nonnegative 1D int64.")
    if np.intersect1d(cids, qids).size:
        raise ExportError("Query IDs appear in the corpus.")
    dim = int(meta["dimension"])
    cstats = check_matrix(d / "corpus_embeddings.npy", cids.shape[0], dim)
    qstats = check_matrix(d / "query_embeddings.npy", qids.shape[0], dim)
    if meta["corpus_size"] != cids.shape[0] or meta["query_count"] != qids.shape[0]:
        raise ExportError("metadata sizes do not match the arrays.")
    if meta["corpus_id_set_id"] != id_set_fingerprint(cids):
        raise ExportError("corpus_id_set_id does not match corpus_ids.npy.")
    for name, digest in meta.get("files_sha256", {}).items():
        if sha256_file(d / name) != digest:
            raise ExportError(f"{name} checksum differs from metadata (corrupted or modified).")
    report: dict[str, Any] = {"path": d.as_posix(), "corpus": cstats, "queries": qstats, "dimension": dim}
    if artifacts_dir is not None:
        art = Path(artifacts_dir)
        subset = art / "subsets" / f"corpus_{cids.shape[0]}.npy"
        if subset.exists() and not np.array_equal(np.load(subset, allow_pickle=False), cids):
            raise ExportError(f"corpus_ids.npy differs from {subset.name} (order or content).")
        queries = pd.read_csv(art / "queries.csv", dtype={"qid": np.int64}, keep_default_na=False)
        if not np.array_equal(queries["qid"].to_numpy(dtype=np.int64), qids):
            raise ExportError("query_ids.npy differs from queries.csv order.")
        n_val = int((queries["split"] == "validation").sum())
        n_test = int((queries["split"] == "test").sum())
        report["query_splits"] = {"validation": n_val, "test": n_test}
        if meta.get("source") == "qqp" and (n_val, n_test) != (1000, 1000):
            raise ExportError(f"Real-protocol exports need 1,000 + 1,000 queries, got {n_val} + {n_test}.")
    return report
