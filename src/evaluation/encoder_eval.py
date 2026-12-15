"""Member 1's exact cosine retrieval reference and semantic Recall@k.

FAISS `IndexFlatIP` over L2-normalized *copies* (originals never mutated), fixed
thread count, positions mapped back to int64 question IDs, best-first results with
ascending-ID tie-breaks among equal scores (fetched with slack; ties exactly at the
far end of the slack window can still differ from a full sort - documented limit).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
import torch

from src.data.tokenizer import TokenCache
from src.encoders.inference import Encoder

NEAR_ZERO_NORM = 1e-12
TIE_SLACK = 10


def validate_vectors(vecs: np.ndarray, ids: np.ndarray, name: str) -> None:
    if not isinstance(vecs, np.ndarray) or vecs.ndim != 2 or vecs.dtype != np.float32:
        raise ValueError(f"{name} must be a 2D float32 array.")
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.shape[0] != vecs.shape[0]:
        raise ValueError(f"{name}: {ids.shape[0]} IDs for {vecs.shape[0]} rows (misaligned).")
    if ids.dtype != np.int64:
        raise ValueError(f"{name} IDs must be int64.")
    if (ids < 0).any():
        raise ValueError(f"{name} IDs must be nonnegative (-1 is reserved).")
    if np.unique(ids).shape[0] != ids.shape[0]:
        raise ValueError(f"{name} IDs are not unique.")
    finite = np.isfinite(vecs).all(axis=1)
    if not finite.all():
        raise ValueError(f"{name} has non-finite rows for IDs {ids[~finite][:10].tolist()}.")
    norms = np.linalg.norm(vecs.astype(np.float64), axis=1)
    bad = norms <= NEAR_ZERO_NORM
    if bad.any():
        raise ValueError(f"{name} has near-zero-norm rows (<= {NEAR_ZERO_NORM}) for IDs {ids[bad][:10].tolist()}.")


def _unit_copy(vecs: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vecs.astype(np.float64), axis=1, keepdims=True)
    return np.ascontiguousarray((vecs / norms).astype(np.float32))


def exact_cosine_search(
    corpus: np.ndarray,
    corpus_ids: np.ndarray,
    queries: np.ndarray,
    k: int = 10,
    query_ids: np.ndarray | None = None,
    threads: int = 1,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k cosine. Returns (ids int64 (Q,k), scores float32 (Q,k)), padded with -1/NaN."""
    if k < 1:
        raise ValueError("k must be >= 1.")
    validate_vectors(corpus, corpus_ids, "corpus")
    if queries.ndim != 2 or queries.shape[1] != corpus.shape[1]:
        raise ValueError(f"Query dim {queries.shape} does not match corpus dim {corpus.shape[1]}.")
    if query_ids is not None:
        validate_vectors(queries, np.asarray(query_ids), "queries")
        overlap = np.intersect1d(query_ids, corpus_ids)
        if overlap.size:
            raise ValueError(f"{overlap.size} queries are inside the indexed corpus, e.g. {overlap[:5].tolist()}.")
    else:
        validate_vectors(queries, np.arange(queries.shape[0], dtype=np.int64), "queries")

    faiss.omp_set_num_threads(int(threads))
    index = faiss.IndexFlatIP(corpus.shape[1])
    index.add(_unit_copy(corpus))
    qn = _unit_copy(queries)
    n = corpus.shape[0]
    fetch = min(n, k + TIE_SLACK)
    out_ids = np.full((queries.shape[0], k), -1, dtype=np.int64)
    out_scores = np.full((queries.shape[0], k), np.nan, dtype=np.float32)
    for start in range(0, queries.shape[0], batch_size):
        scores, pos = index.search(qn[start : start + batch_size], fetch)  # FAISS: scores first
        for r in range(scores.shape[0]):
            valid = pos[r] >= 0
            ids_r = corpus_ids[pos[r][valid]]
            sc_r = scores[r][valid]
            order = np.lexsort((ids_r, -sc_r.astype(np.float64)))[:k]
            out_ids[start + r, : order.size] = ids_r[order]
            out_scores[start + r, : order.size] = sc_r[order]
    return out_ids, out_scores


def semantic_recall_at_k(
    query_ids: np.ndarray,
    retrieved_ids: np.ndarray,
    ground_truth: dict[str, list[int]],
    k: int = 10,
) -> tuple[float, np.ndarray]:
    """Mean over queries of |R_k(q) n G(q)| / |G(q)|; duplicates/-1/self IDs ignored."""
    if len(query_ids) == 0 or len(query_ids) != len(retrieved_ids):
        raise ValueError("invalid query/result alignment")
    recalls = []
    for qid, row in zip(query_ids, retrieved_ids):
        qid = int(qid)
        relevant = set(map(int, ground_truth.get(str(qid), [])))
        if not relevant or qid in relevant:
            raise ValueError(f"invalid relevance for {qid}")
        found = {int(x) for x in list(row)[:k] if int(x) >= 0 and int(x) != qid}
        recalls.append(len(found & relevant) / len(relevant))
    arr = np.asarray(recalls, dtype=np.float64)
    return float(arr.mean()), arr


@dataclass
class EvalData:
    """Frozen shared manifests needed for semantic evaluation."""

    queries: pd.DataFrame
    ground_truth: dict[str, list[int]]
    subsets: dict[int, np.ndarray]
    cache: TokenCache
    artifacts_dir: Path

    @classmethod
    def load(cls, artifacts_dir: str | Path, vocab_dir: str | Path) -> "EvalData":
        art = Path(artifacts_dir)
        queries = pd.read_csv(art / "queries.csv", dtype={"qid": np.int64, "text": str, "split": str}, keep_default_na=False)
        with (art / "ground_truth.json").open(encoding="utf-8") as fh:
            gt = json.load(fh)
        subsets = {}
        for p in sorted((art / "subsets").glob("corpus_*.npy")):
            subsets[int(p.stem.split("_")[1])] = np.load(p, allow_pickle=False)
        cache = TokenCache.load(Path(vocab_dir) / "token_cache.npz")
        return cls(queries=queries, ground_truth=gt, subsets=subsets, cache=cache, artifacts_dir=art)

    def query_ids(self, split: str) -> np.ndarray:
        if split not in ("validation", "test", "all"):
            raise ValueError(f"split must be validation, test or all; got {split!r}.")
        q = self.queries if split == "all" else self.queries.loc[self.queries["split"] == split]
        ids = q["qid"].to_numpy(dtype=np.int64)
        if ids.size == 0:
            raise ValueError(f"No queries for split {split!r}.")
        return ids

    def corpus_ids(self, size: int) -> np.ndarray:
        if size not in self.subsets:
            raise ValueError(f"No subset manifest corpus_{size}.npy (available: {sorted(self.subsets)}).")
        ids = self.subsets[size]
        # Every relevance target must be indexed in every benchmark subset.
        targets = np.unique(np.fromiter((t for v in self.ground_truth.values() for t in v), dtype=np.int64))
        missing = np.setdiff1d(targets, ids)
        if missing.size:
            raise ValueError(f"{missing.size} relevance targets missing from corpus_{size}.")
        return ids


def encode_ids(encoder: Encoder, cache: TokenCache, ids: np.ndarray, progress: bool = False) -> np.ndarray:
    return encoder.encode_token_ids(cache.sequences(ids), progress=progress)


def evaluate(
    encoder: Encoder,
    data: EvalData,
    split: str,
    corpus_size: int,
    k: int = 10,
    threads: int = 1,
    corpus_embeddings: np.ndarray | None = None,
    query_embeddings: np.ndarray | None = None,
    query_ids: np.ndarray | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    """Encode (or reuse) corpus/query vectors, exact cosine search, semantic recall."""
    cids = data.corpus_ids(corpus_size)
    qids = data.query_ids(split) if query_ids is None else np.asarray(query_ids, dtype=np.int64)
    t0 = time.perf_counter()
    cvec = encode_ids(encoder, data.cache, cids, progress=progress) if corpus_embeddings is None else corpus_embeddings
    t1 = time.perf_counter()
    qvec = encode_ids(encoder, data.cache, qids) if query_embeddings is None else query_embeddings
    t2 = time.perf_counter()
    ids, scores = exact_cosine_search(cvec, cids, qvec, k=k, query_ids=qids, threads=threads)
    t3 = time.perf_counter()
    recall, per_query = semantic_recall_at_k(qids, ids, data.ground_truth, k=k)
    norms = np.linalg.norm(cvec, axis=1)
    return {
        "recall_at_k": recall,
        "k": k,
        "split": split,
        "corpus_size": int(cids.shape[0]),
        "n_queries": int(qids.shape[0]),
        "query_ids": qids,
        "retrieved_ids": ids,
        "retrieved_scores": scores,
        "per_query_recall": per_query,
        "encode_corpus_seconds": t1 - t0,
        "encode_queries_seconds": t2 - t1,
        "search_seconds": t3 - t2,
        "corpus_norm_stats": {
            "mean": float(norms.mean()),
            "min": float(norms.min()),
            "max": float(norms.max()),
            "fraction_below_1e-3": float((norms < 1e-3).mean()),
        },
        "boundary_ties": int(np.sum(scores[:, -1] == scores[:, -2])) if k >= 2 else 0,
    }


def measure_latency(
    encoder: Encoder,
    texts: list[str],
    corpus: np.ndarray,
    corpus_ids: np.ndarray,
    k: int = 10,
    warmup: int = 20,
    threads: int = 1,
) -> dict[str, float]:
    """Single-query encode-only, search-only (exact Flat) and end-to-end latency in ms."""
    faiss.omp_set_num_threads(int(threads))
    index = faiss.IndexFlatIP(corpus.shape[1])
    index.add(_unit_copy(corpus))
    cuda = encoder.device.type == "cuda"

    def _sync() -> None:
        if cuda:
            torch.cuda.synchronize()

    for t in texts[:warmup]:
        v = encoder.encode([t])
        index.search(_unit_copy(v), k)
    enc_ms, search_ms, e2e_ms = [], [], []
    for t in texts:
        _sync()
        a = time.perf_counter_ns()
        v = encoder.encode([t])
        _sync()
        b = time.perf_counter_ns()
        _, pos = index.search(_unit_copy(v), k)
        _ = corpus_ids[pos[0][pos[0] >= 0]]
        c = time.perf_counter_ns()
        enc_ms.append((b - a) / 1e6)
        search_ms.append((c - b) / 1e6)
        e2e_ms.append((c - a) / 1e6)

    def stats(x: list[float], name: str) -> dict[str, float]:
        arr = np.asarray(x)
        return {f"{name}_mean_ms": float(arr.mean()), f"{name}_p50_ms": float(np.percentile(arr, 50)), f"{name}_p95_ms": float(np.percentile(arr, 95))}

    return {**stats(enc_ms, "encode"), **stats(search_ms, "search"), **stats(e2e_ms, "end_to_end"), "n": len(texts), "device": str(encoder.device), "faiss_threads": int(threads)}
