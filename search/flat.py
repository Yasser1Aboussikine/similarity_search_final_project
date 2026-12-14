"""Exact brute-force similarity search via FAISS IndexFlat + IndexIDMap2 and caching.

Role in pipeline:
    Provides the 100%-recall exact baseline (`FlatIndex`) against which all
    approximate indexes (LSH, IVF, HNSW) are evaluated for ANN Recall@k and
    latency speedup. Also provides a provenance-safe exact-result cache keyed by
    `(artifact_identity, corpus_size, metric, normalize, k)` (plus query/exclusion
    digests) so multi-parameter ANN sweeps reuse exact top-k neighbors safely
    without redundant O(Q * N * d) scans.
"""

from __future__ import annotations

from typing import Any

import faiss
import numpy as np

from search.base import (
    compute_artifact_fingerprint,
    finalize_query_results,
    validate_embeddings,
    validate_exclude_ids,
    validate_ids,
    validate_k,
)
from search.metrics import is_higher_better, preprocess_vectors, validate_metric


class FlatIndex:
    """Exact nearest-neighbor search wrapping FAISS `IndexFlatIP` / `IndexFlatL2`.

    Why `IndexIDMap2` is required:
        Raw `faiss.IndexFlatIP` and `faiss.IndexFlatL2` only assign sequential
        0-based row numbers (`0 .. N-1`) to added vectors. Real corpora, nested
        subsets, and our mock datasets use non-contiguous `int64` question IDs.
        Wrapping the flat index inside `faiss.IndexIDMap2` lets us call
        `add_with_ids(vectors, ids)` so FAISS maintains an internal offset->ID
        lookup table (plus a reverse ID->offset hash table) and returns true
        external `int64` IDs directly.
    """

    def __init__(
        self,
        metric: str = "cosine",
        normalize: bool = True,
    ) -> None:
        self.metric: str = validate_metric(metric)
        # Note: for `cosine`, `preprocess_vectors` ALWAYS unit-normalizes even if
        # `self.normalize` is False, preserving true cosine semantics.
        self.normalize: bool = bool(normalize)
        self._higher_better: bool = is_higher_better(self.metric)

        self._dim: int | None = None
        self._ntotal: int = 0
        self._index: faiss.IndexIDMap2 | None = None
        self.last_short_result_rate: float = 0.0

    @property
    def is_built(self) -> bool:
        return self._index is not None and self._dim is not None

    def build(self, embeddings: np.ndarray, ids: np.ndarray) -> None:
        """Preprocess corpus vectors and add them with original int64 IDs."""
        valid_emb = validate_embeddings(embeddings, name="embeddings")
        valid_ids = validate_ids(ids, expected_len=valid_emb.shape[0], name="ids")

        proc_emb = preprocess_vectors(
            valid_emb,
            metric=self.metric,
            normalize=self.normalize,
        )

        # Sort copies by ascending ID prior to insertion so internal FAISS scan
        # order aligns deterministically with our ascending-ID tie-break policy.
        id_order = np.argsort(valid_ids)
        ordered_emb = np.ascontiguousarray(proc_emb[id_order], dtype=np.float32)
        ordered_ids = np.ascontiguousarray(valid_ids[id_order], dtype=np.int64)

        dim = int(ordered_emb.shape[1])
        base_index: faiss.Index
        if self._higher_better:
            base_index = faiss.IndexFlatIP(dim)
        else:
            base_index = faiss.IndexFlatL2(dim)

        id_map = faiss.IndexIDMap2(base_index)
        id_map.add_with_ids(ordered_emb, ordered_ids)

        self._dim = dim
        self._ntotal = int(id_map.ntotal)
        self._index = id_map

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        exclude_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return exact top-k `(ids, scores)` of shapes `(Q, k)` (`int64`, `float32`)."""
        if self._index is None or self._dim is None:
            raise RuntimeError("FlatIndex.search() called before build().")

        valid_k = validate_k(k)
        valid_q = validate_embeddings(queries, name="queries", expected_dim=self._dim)
        num_q = valid_q.shape[0]
        valid_exclude = (
            validate_exclude_ids(exclude_ids, num_q) if exclude_ids is not None else None
        )

        proc_q = preprocess_vectors(
            valid_q,
            metric=self.metric,
            normalize=self.normalize,
        )

        # Overfetch by +1 when self-exclusion is active (and +4 slack when corpus
        # permits so any exact score ties right at the k-th cutoff are resolved
        # deterministically by ascending ID in `finalize_query_results`).
        extra = (1 if valid_exclude is not None else 0) + 4
        fetch_k = min(self._ntotal, valid_k + extra)

        # IMPORTANT: FAISS `index.search` returns `(scores, ids)` — the reverse
        # of our `SearchIndex` protocol `(ids, scores)`. Unpack accordingly!
        raw_scores, raw_ids = self._index.search(proc_q, fetch_k)

        out_ids, out_scores, short_rate = finalize_query_results(
            raw_ids=np.asarray(raw_ids, dtype=np.int64),
            raw_scores=np.asarray(raw_scores, dtype=np.float32),
            k=valid_k,
            higher_is_better=self._higher_better,
            exclude_ids=valid_exclude,
        )
        self.last_short_result_rate = short_rate
        return out_ids, out_scores

    def index_bytes(self) -> int:
        """Return exact serialized FAISS index footprint in bytes."""
        if self._index is None:
            return 0
        return int(faiss.serialize_index(self._index).nbytes)

    def get_params(self) -> dict[str, Any]:
        return {"metric": self.metric, "normalize": self.normalize}


ExactCacheKey = tuple[str, int, str, bool, int, str, str]


class ExactResultCache:
    """In-memory cache for exact Flat search ground-truth neighbors.

    Keyed explicitly by `(artifact_identity, corpus_size, metric, normalize, k)`
    plus digests of the query matrix and `exclude_ids` vector so ANN benchmarks
    safely reuse exact results across hyperparameter sweeps while automatically
    invalidating whenever any dataset, subset, metric, normalization, or top-k
    setting changes.
    """

    def __init__(self) -> None:
        self._store: dict[ExactCacheKey, tuple[np.ndarray, np.ndarray]] = {}
        self.hits: int = 0
        self.misses: int = 0

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def make_key(
        self,
        artifact_identity: str,
        corpus_size: int,
        metric: str,
        normalize: bool,
        k: int,
        queries: np.ndarray,
        exclude_ids: np.ndarray | None = None,
    ) -> ExactCacheKey:
        canonical_metric = validate_metric(metric)
        # For cosine, normalize=False and normalize=True execute identical unit-norm
        # math, yet we still preserve `bool(normalize)` in the cache key per contract
        # so explicit config toggles never alias silently.
        q_dummy_ids = np.arange(queries.shape[0], dtype=np.int64)
        q_digest = compute_artifact_fingerprint(queries, q_dummy_ids)
        if exclude_ids is None:
            ex_digest = "none"
        else:
            ex_arr = np.ascontiguousarray(exclude_ids, dtype=np.int64)
            ex_digest = compute_artifact_fingerprint(
                np.zeros((1, 1), dtype=np.float32),
                np.where(ex_arr >= 0, ex_arr, np.int64(0)) ^ np.int64(ex_arr < 0),
                artifact_identity=memoryview(ex_arr).tobytes().hex()[:64],
            )
        return (
            str(artifact_identity),
            int(corpus_size),
            canonical_metric,
            bool(normalize),
            int(k),
            q_digest,
            ex_digest,
        )

    def get_or_compute(
        self,
        corpus_embeddings: np.ndarray,
        corpus_ids: np.ndarray,
        queries: np.ndarray,
        k: int = 10,
        metric: str = "cosine",
        normalize: bool = True,
        artifact_identity: str | None = None,
        exclude_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fetch cached exact `(ids, scores)` or build+run `FlatIndex` on miss."""
        resolved_identity = artifact_identity or compute_artifact_fingerprint(
            corpus_embeddings, corpus_ids
        )
        key = self.make_key(
            artifact_identity=resolved_identity,
            corpus_size=int(corpus_embeddings.shape[0]),
            metric=metric,
            normalize=normalize,
            k=k,
            queries=queries,
            exclude_ids=exclude_ids,
        )
        cached = self._store.get(key)
        if cached is not None:
            self.hits += 1
            return cached[0].copy(), cached[1].copy()

        self.misses += 1
        flat = FlatIndex(metric=metric, normalize=normalize)
        flat.build(corpus_embeddings, corpus_ids)
        ids_out, scores_out = flat.search(queries, k=k, exclude_ids=exclude_ids)
        self._store[key] = (ids_out.copy(), scores_out.copy())
        return ids_out, scores_out


DEFAULT_EXACT_CACHE = ExactResultCache()
