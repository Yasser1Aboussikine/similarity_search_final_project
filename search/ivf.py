"""Inverted File (IVF) approximate similarity search via FAISS IndexIVFFlat.

Role in pipeline:
    Partitions the embedding space into `nlist` Voronoi cells via coarse k-means
    clustering during `build()` (`index.train`), assigns every corpus vector to
    its nearest centroid's inverted list (`add_with_ids`), and at query time
    inspects only the `nprobe` closest cells (`nprobe << nlist`) to trade a tiny
    recall drop for sub-linear scan latency.

Why `IndexIDMap2` is NOT wrapped around `IndexIVFFlat`:
    Unlike `IndexFlat` and `IndexHNSWFlat`, FAISS's `IndexIVF` hierarchy stores
    an explicit `int64` ID alongside each inverted-list entry natively, so
    `IndexIVFFlat.add_with_ids(vectors, ids)` works directly out of the box.
"""

from __future__ import annotations

import warnings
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


class IVFIndex:
    """FAISS `IndexIVFFlat` wrapper with coarse k-means clustering and `nprobe` control."""

    def __init__(
        self,
        nlist: int = 512,
        nprobe: int = 16,
        metric: str = "cosine",
        normalize: bool = True,
        seed: int = 42,
    ) -> None:
        if isinstance(nlist, bool) or not isinstance(nlist, (int, np.integer)) or int(nlist) < 1:
            raise ValueError(f"nlist must be an integer >= 1, got {nlist!r}.")
        if isinstance(nprobe, bool) or not isinstance(nprobe, (int, np.integer)) or int(nprobe) < 1:
            raise ValueError(f"nprobe must be an integer >= 1, got {nprobe!r}.")

        self.nlist: int = int(nlist)
        self.nprobe: int = int(nprobe)
        self.metric: str = validate_metric(metric)
        self.normalize: bool = bool(normalize)
        self.seed: int = int(seed)
        self._higher_better: bool = is_higher_better(self.metric)

        self._dim: int | None = None
        self._ntotal: int = 0
        self._effective_nlist: int = self.nlist
        self._effective_nprobe: int = min(self.nprobe, self.nlist)
        self._quantizer: faiss.Index | None = None
        self._index: faiss.IndexIVFFlat | None = None
        self.last_short_result_rate: float = 0.0

    @property
    def is_built(self) -> bool:
        return self._index is not None and self._dim is not None

    def build(self, embeddings: np.ndarray, ids: np.ndarray) -> None:
        """Train coarse Voronoi centroids on preprocessed corpus and populate lists."""
        valid_emb = validate_embeddings(embeddings, name="embeddings")
        valid_ids = validate_ids(ids, expected_len=valid_emb.shape[0], name="ids")

        proc_emb = preprocess_vectors(
            valid_emb,
            metric=self.metric,
            normalize=self.normalize,
        )

        # Sort copies by ascending ID so intra-list scan order is deterministic.
        id_order = np.argsort(valid_ids)
        ordered_emb = np.ascontiguousarray(proc_emb[id_order], dtype=np.float32)
        ordered_ids = np.ascontiguousarray(valid_ids[id_order], dtype=np.int64)

        num_n, dim = ordered_emb.shape
        effective_nlist = self.nlist
        if num_n < self.nlist:
            warnings.warn(
                f"Corpus size ({num_n}) is smaller than configured nlist ({self.nlist}); "
                f"clamping effective nlist to {num_n} so FAISS k-means training succeeds.",
                UserWarning,
                stacklevel=2,
            )
            effective_nlist = num_n

        effective_nprobe = min(self.nprobe, effective_nlist)

        if self._higher_better:
            quantizer: faiss.Index = faiss.IndexFlatIP(dim)
            faiss_metric = faiss.METRIC_INNER_PRODUCT
        else:
            quantizer = faiss.IndexFlatL2(dim)
            faiss_metric = faiss.METRIC_L2

        ivf_index = faiss.IndexIVFFlat(quantizer, int(dim), int(effective_nlist), faiss_metric)
        ivf_index.cp.seed = self.seed

        # Must hold a Python reference to `quantizer` on `self` so SWIG/Python GC
        # never frees the coarse quantizer while `ivf_index` is alive.
        ivf_index.train(ordered_emb)
        ivf_index.add_with_ids(ordered_emb, ordered_ids)
        ivf_index.nprobe = int(effective_nprobe)

        self._dim = int(dim)
        self._ntotal = int(ivf_index.ntotal)
        self._effective_nlist = int(effective_nlist)
        self._effective_nprobe = int(effective_nprobe)
        self._quantizer = quantizer
        self._index = ivf_index

    def set_nprobe(self, nprobe: int) -> None:
        """Dynamically adjust `nprobe` at query time without rebuilding the index."""
        if isinstance(nprobe, bool) or not isinstance(nprobe, (int, np.integer)) or int(nprobe) < 1:
            raise ValueError(f"nprobe must be an integer >= 1, got {nprobe!r}.")
        self.nprobe = int(nprobe)
        if self._index is not None:
            self._effective_nprobe = min(self.nprobe, self._effective_nlist)
            self._index.nprobe = self._effective_nprobe

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        exclude_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Probe top `nprobe` Voronoi cells and return `(ids, scores)` of shape `(Q, k)`."""
        if self._index is None or self._dim is None:
            raise RuntimeError("IVFIndex.search() called before build().")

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

        self._effective_nprobe = min(self.nprobe, self._effective_nlist)
        self._index.nprobe = self._effective_nprobe

        extra = (1 if valid_exclude is not None else 0) + 4
        fetch_k = min(self._ntotal, valid_k + extra)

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
        """Return exact serialized FAISS IVF index footprint in bytes."""
        if self._index is None:
            return 0
        return int(faiss.serialize_index(self._index).nbytes)

    def get_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "nlist": self.nlist,
            "nprobe": self.nprobe,
        }
        if self._effective_nlist != self.nlist:
            params["effective_nlist"] = self._effective_nlist
        return params
