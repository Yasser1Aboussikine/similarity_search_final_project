"""Hierarchical Navigable Small World (HNSW) search via FAISS IndexHNSWFlat.

Role in pipeline:
    Primary sub-50ms CPU retrieval engine up to 500k vectors. Builds a multi-layer
    proximity graph where upper layers provide long-range greedy highway hops and
    layer 0 performs fine-grained beam search of width `efSearch`.

Key FAISS HNSW invariants (for oral defense):
    1. `IndexIDMap2` wrapper: `IndexHNSWFlat` only tracks internal 0..N-1 node
       indices; wrapping in `faiss.IndexIDMap2` preserves arbitrary non-contiguous
       `int64` corpus question IDs via `add_with_ids`.
    2. `efConstruction` vs `efSearch`: `efConstruction` controls the candidate
       beam width while wiring bidirectional graph edges during `build()` (so it
       MUST be set before `add_with_ids`), whereas `efSearch` controls query-time
       beam exploration on layer 0 (adjustable dynamically without rebuilding).
    3. `efSearch >= k`: HNSW maintains a bounded priority queue of size `efSearch`
       during graph traversal; if `efSearch < fetch_k`, the traversal heap cannot
       even hold `k` distinct results, so we strictly enforce `efSearch >= fetch_k`.
"""

from __future__ import annotations

from typing import Any

import faiss
import numpy as np

from search.base import (
    finalize_query_results,
    validate_embeddings,
    validate_exclude_ids,
    validate_ids,
    validate_k,
)
from search.metrics import is_higher_better, preprocess_vectors, validate_metric


class HNSWIndex:
    """FAISS `IndexHNSWFlat` + `IndexIDMap2` wrapper for sub-millisecond ANN search."""

    def __init__(
        self,
        M: int = 32,
        ef_construction: int = 200,
        ef_search: int = 64,
        metric: str = "cosine",
        normalize: bool = True,
    ) -> None:
        if isinstance(M, bool) or not isinstance(M, (int, np.integer)) or int(M) < 2:
            raise ValueError(f"HNSW M (max links per node) must be >= 2, got {M!r}.")
        if (
            isinstance(ef_construction, bool)
            or not isinstance(ef_construction, (int, np.integer))
            or int(ef_construction) < 1
        ):
            raise ValueError(
                f"ef_construction must be an integer >= 1, got {ef_construction!r}."
            )
        if (
            isinstance(ef_search, bool)
            or not isinstance(ef_search, (int, np.integer))
            or int(ef_search) < 1
        ):
            raise ValueError(f"ef_search must be an integer >= 1, got {ef_search!r}.")

        self.M: int = int(M)
        self.ef_construction: int = int(ef_construction)
        self.ef_search: int = int(ef_search)
        self.metric: str = validate_metric(metric)
        self.normalize: bool = bool(normalize)
        self._higher_better: bool = is_higher_better(self.metric)

        self._dim: int | None = None
        self._ntotal: int = 0
        self._base_index: faiss.IndexHNSWFlat | None = None
        self._index: faiss.IndexIDMap2 | None = None
        self.last_short_result_rate: float = 0.0

    @property
    def is_built(self) -> bool:
        return self._index is not None and self._dim is not None

    def build(self, embeddings: np.ndarray, ids: np.ndarray) -> None:
        """Construct multi-layer HNSW proximity graph mapped to original int64 IDs."""
        valid_emb = validate_embeddings(embeddings, name="embeddings")
        valid_ids = validate_ids(ids, expected_len=valid_emb.shape[0], name="ids")

        proc_emb = preprocess_vectors(
            valid_emb,
            metric=self.metric,
            normalize=self.normalize,
        )

        id_order = np.argsort(valid_ids)
        ordered_emb = np.ascontiguousarray(proc_emb[id_order], dtype=np.float32)
        ordered_ids = np.ascontiguousarray(valid_ids[id_order], dtype=np.int64)

        dim = int(ordered_emb.shape[1])
        faiss_metric = (
            faiss.METRIC_INNER_PRODUCT if self._higher_better else faiss.METRIC_L2
        )

        base_index = faiss.IndexHNSWFlat(dim, self.M, faiss_metric)
        # Must configure `efConstruction` BEFORE adding vectors because HNSW links
        # edges incrementally upon insertion.
        base_index.hnsw.efConstruction = self.ef_construction
        base_index.hnsw.efSearch = self.ef_search

        id_map = faiss.IndexIDMap2(base_index)
        id_map.add_with_ids(ordered_emb, ordered_ids)

        self._dim = dim
        self._ntotal = int(id_map.ntotal)
        self._base_index = base_index
        self._index = id_map

    def set_ef_search(self, ef_search: int) -> None:
        """Dynamically update query-time beam width `efSearch` without rebuilding."""
        if (
            isinstance(ef_search, bool)
            or not isinstance(ef_search, (int, np.integer))
            or int(ef_search) < 1
        ):
            raise ValueError(f"ef_search must be an integer >= 1, got {ef_search!r}.")
        self.ef_search = int(ef_search)
        if self._base_index is not None:
            self._base_index.hnsw.efSearch = self.ef_search

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        exclude_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Traverse HNSW graph and return `(ids, scores)` of shape `(Q, k)`."""
        if self._index is None or self._base_index is None or self._dim is None:
            raise RuntimeError("HNSWIndex.search() called before build().")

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

        # Overfetch by +1 only when exclude_ids is supplied per frozen contract.
        overfetch = 1 if valid_exclude is not None else 0
        fetch_k = min(self._ntotal, valid_k + overfetch)

        # Enforce `efSearch >= k` (and `>= fetch_k`) so HNSW's layer-0 beam heap
        # has sufficient capacity to retain all requested neighbors.
        effective_ef = max(self.ef_search, valid_k, fetch_k)
        self._base_index.hnsw.efSearch = int(effective_ef)

        # IMPORTANT: FAISS returns `(scores, ids)` — reverse to `(ids, scores)`.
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
        """Return exact serialized FAISS HNSW index footprint in bytes."""
        if self._index is None:
            return 0
        return int(faiss.serialize_index(self._index).nbytes)

    def get_params(self) -> dict[str, Any]:
        return {
            "M": self.M,
            "ef_construction": self.ef_construction,
            "ef_search": self.ef_search,
        }
