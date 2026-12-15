"""Custom Random-Hyperplane Locality-Sensitive Hashing (LSH) in pure NumPy.

Role in pipeline:
    Implements Charikar's SimHash / Random-Hyperplane LSH entirely from scratch
    using only NumPy (zero FAISS dependency) to demonstrate algorithmic mastery
    of randomized hashing, bit-packing, multi-table candidate generation, and
    exact candidate reranking.

Theory & bit-packing mechanics (for oral defense):
    1. Hyperplane hashing: Draw `L = n_tables` hash tables, each containing
       `B = n_bits` random hyperplanes with normals `r ~ N(0, I_d)`. For any two
       vectors `u, v`, a random hyperplane separates them iff it slices through
       the angle `theta = arccos(cos(u, v))` between them, giving single-bit
       collision probability `p = 1 - theta / pi`.
    2. AND-then-OR amplification: Requiring all `B` bits in a table to match
       lowers collision probability to `p^B` (shrinking false-positive bucket
       sizes). Taking the union of buckets across `L` independent tables raises
       overall collision probability to `1 - (1 - p^B)^L`, sculpting an S-curve
       that keeps true near neighbors while pruning distant corpus points.
    3. Integer bit-packing: For `B <= 64`, each boolean sign vector
       `b in {0, 1}^B` is mapped to an unsigned integer key
       `key = sum_{j=0}^{B-1} b_j * 2^j` via a single vectorized dot product
       against bit weights `[1, 2, 4, ..., 2^{B-1}]`, enabling O(1) Python hash
       table lookup per table. For `B > 64`, `np.packbits` packs rows into
       immutable `bytes` keys.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from typing import Any

import numpy as np

from search.base import (
    PADDING_ID,
    PADDING_SCORE,
    validate_embeddings,
    validate_exclude_ids,
    validate_ids,
    validate_k,
)
from search.metrics import (
    is_higher_better,
    preprocess_vectors,
    score_candidates,
    validate_metric,
)

VALID_FALLBACKS: tuple[str, ...] = ("none", "exact")


class LSHIndex:
    """Pure-NumPy Random-Hyperplane LSH index with exact candidate reranking."""

    def __init__(
        self,
        n_bits: int = 12,
        n_tables: int = 16,
        metric: str = "cosine",
        normalize: bool = True,
        fallback: str | None = "none",
        seed: int = 42,
        build_batch_size: int = 16_384,
    ) -> None:
        if isinstance(n_bits, bool) or not isinstance(n_bits, (int, np.integer)) or int(n_bits) < 1:
            raise ValueError(f"n_bits must be an integer >= 1, got {n_bits!r}.")
        if isinstance(n_tables, bool) or not isinstance(n_tables, (int, np.integer)) or int(n_tables) < 1:
            raise ValueError(f"n_tables must be an integer >= 1, got {n_tables!r}.")

        cleaned_fb = "none" if fallback is None else str(fallback).strip().lower()
        if cleaned_fb not in VALID_FALLBACKS:
            raise ValueError(
                f"fallback must be one of {VALID_FALLBACKS}, got {fallback!r}."
            )

        self.n_bits: int = int(n_bits)
        self.n_tables: int = int(n_tables)
        self.metric: str = validate_metric(metric)
        self.normalize: bool = bool(normalize)
        self.fallback: str = cleaned_fb
        self.seed: int = int(seed)
        self.build_batch_size: int = max(1, int(build_batch_size))
        self._higher_better: bool = is_higher_better(self.metric)

        self._dim: int | None = None
        self._corpus_vecs: np.ndarray | None = None
        self._ids: np.ndarray | None = None
        self._hyperplanes: np.ndarray | None = None  # Shape: (n_tables, n_bits, d)
        self._planes_T: np.ndarray | None = None     # Shape: (n_tables, d, n_bits)
        self._bit_weights: np.ndarray | None = None  # Shape: (n_bits,) uint64 when n_bits <= 64
        self._tables: list[dict[int | bytes, np.ndarray]] = []

        # Telemetry updated on every `search()` call for diagnostics & reporting.
        self.last_avg_candidates: float = 0.0
        self.last_short_result_rate: float = 0.0
        self.last_fallback_rate: float = 0.0
        self.total_fallback_queries: int = 0

    @property
    def is_built(self) -> bool:
        return self._corpus_vecs is not None and self._dim is not None

    def _pack_sign_bits(self, signs: np.ndarray) -> np.ndarray | list[list[bytes]]:
        """Pack boolean projection signs of shape `(L, M, B)` into bucket keys.

        When `B <= 64`, returns a `(L, M)` `uint64` array via vectorized bit-weight
        multiplication. When `B > 64`, packs bits into compact `bytes` objects.
        """
        if self._bit_weights is not None:
            # `signs` is bool (0 or 1); matrix-vector product with [2^0, ..., 2^{B-1}]
            # packs all B bits into a single uint64 integer per table & vector.
            return signs.astype(np.uint64) @ self._bit_weights

        packed = np.packbits(signs, axis=-1)  # Shape: (L, M, ceil(B / 8))
        num_l, num_m, _ = packed.shape
        return [
            [packed[t, m].tobytes() for m in range(num_m)]
            for t in range(num_l)
        ]

    def compute_signatures(self, vectors: np.ndarray) -> np.ndarray | list[list[bytes]]:
        """Compute `L` hash bucket signatures for preprocessed `(M, d)` vectors."""
        if self._planes_T is None:
            raise RuntimeError("Hyperplanes are not initialized; call build() first.")
        # Batched matmul: (1, M, d) @ (L, d, B) -> (L, M, B), matching `X @ planes[t].T >= 0`.
        projections = np.matmul(vectors[np.newaxis, :, :], self._planes_T)
        signs = projections >= 0.0
        return self._pack_sign_bits(signs)

    def build(self, embeddings: np.ndarray, ids: np.ndarray) -> None:
        """Sample seeded Gaussian hyperplanes, hash corpus in batches, and store vectors."""
        valid_emb = validate_embeddings(embeddings, name="embeddings")
        valid_ids = validate_ids(ids, expected_len=valid_emb.shape[0], name="ids")

        proc_emb = preprocess_vectors(
            valid_emb,
            metric=self.metric,
            normalize=self.normalize,
        )

        num_n, dim = proc_emb.shape
        rng = np.random.default_rng(self.seed)
        hyperplanes = rng.standard_normal(
            (self.n_tables, self.n_bits, dim)
        ).astype(np.float32)

        self._dim = int(dim)
        self._corpus_vecs = proc_emb
        self._ids = np.array(valid_ids, dtype=np.int64, copy=True, order="C")
        self._hyperplanes = hyperplanes
        self._planes_T = np.ascontiguousarray(
            np.transpose(hyperplanes, (0, 2, 1)), dtype=np.float32
        )
        if self.n_bits <= 64:
            self._bit_weights = np.uint64(1) << np.arange(self.n_bits, dtype=np.uint64)
        else:
            self._bit_weights = None

        temp_tables: list[dict[int | bytes, list[int]]] = [
            defaultdict(list) for _ in range(self.n_tables)
        ]

        # Project corpus in memory-bounded batches so peak build RAM stays small
        # even at N = 500,000 vectors.
        for start in range(0, num_n, self.build_batch_size):
            end = min(start + self.build_batch_size, num_n)
            batch = proc_emb[start:end]
            keys = self.compute_signatures(batch)

            if isinstance(keys, np.ndarray):
                # Vectorised grouping: sort rows by bucket key once per table and
                # split into runs (no per-row Python loop; matters at N=500k).
                rows = np.arange(start, end, dtype=np.int64)
                for t in range(self.n_tables):
                    table_dict = temp_tables[t]
                    order = np.argsort(keys[t], kind="stable")
                    sorted_keys = keys[t][order]
                    uniq, first = np.unique(sorted_keys, return_index=True)
                    for key_int, group in zip(uniq.tolist(), np.split(rows[order], first[1:])):
                        table_dict[int(key_int)].extend(group.tolist())
            else:
                for t in range(self.n_tables):
                    table_dict = temp_tables[t]
                    t_keys = keys[t]
                    for offset, key_bytes in enumerate(t_keys):
                        table_dict[key_bytes].append(start + offset)

        # Freeze bucket lists into compact int32 NumPy arrays (~7x smaller than
        # Python int lists and directly consumable by `np.concatenate`).
        self._tables = [
            {
                bucket_key: np.asarray(row_list, dtype=np.int32)
                for bucket_key, row_list in table_dict.items()
            }
            for table_dict in temp_tables
        ]

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        exclude_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Hash queries across `L` tables, union candidates, and exact-rerank top-k."""
        if self._corpus_vecs is None or self._ids is None or self._dim is None:
            raise RuntimeError("LSHIndex.search() called before build().")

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
        query_keys = self.compute_signatures(proc_q)

        out_ids = np.full((num_q, valid_k), PADDING_ID, dtype=np.int64)
        out_scores = np.full((num_q, valid_k), PADDING_SCORE, dtype=np.float32)

        total_candidates = 0
        short_queries = 0
        fallback_queries = 0
        all_rows: np.ndarray | None = None

        for q_idx in range(num_q):
            matched_buckets: list[np.ndarray] = []
            if isinstance(query_keys, np.ndarray):
                for t in range(self.n_tables):
                    bucket = self._tables[t].get(int(query_keys[t, q_idx]))
                    if bucket is not None:
                        matched_buckets.append(bucket)
            else:
                for t in range(self.n_tables):
                    bucket = self._tables[t].get(query_keys[t][q_idx])
                    if bucket is not None:
                        matched_buckets.append(bucket)

            if len(matched_buckets) == 0:
                cand_rows = np.empty((0,), dtype=np.int32)
            elif len(matched_buckets) == 1:
                # A single table's bucket already contains unique corpus rows.
                cand_rows = matched_buckets[0]
            else:
                # Deduplicated union of candidate row indices across all L tables.
                cand_rows = np.unique(np.concatenate(matched_buckets))

            excluded_id = (
                int(valid_exclude[q_idx])
                if valid_exclude is not None and valid_exclude[q_idx] >= 0
                else -1
            )
            if excluded_id >= 0 and cand_rows.size > 0:
                cand_rows = cand_rows[self._ids[cand_rows] != excluded_id]

            # Record pre-fallback candidate count discovered by LSH buckets alone.
            total_candidates += int(cand_rows.size)

            if cand_rows.size < valid_k and self.fallback == "exact":
                # Explicit exact fallback (never silent; counted in telemetry and
                # naturally included inside `perf_counter_ns()` search timing).
                fallback_queries += 1
                self.total_fallback_queries += 1
                if all_rows is None:
                    all_rows = np.arange(self._ids.shape[0], dtype=np.int32)
                cand_rows = all_rows
                if excluded_id >= 0:
                    cand_rows = cand_rows[self._ids[cand_rows] != excluded_id]

            if cand_rows.size == 0:
                short_queries += 1
                continue

            cand_vecs = self._corpus_vecs[cand_rows]
            cand_ids = self._ids[cand_rows]
            cand_scores = score_candidates(proc_q[q_idx], cand_vecs, metric=self.metric)

            primary = (
                -cand_scores.astype(np.float64)
                if self._higher_better
                else cand_scores.astype(np.float64)
            )
            order = np.lexsort((cand_ids, primary))

            take = min(valid_k, order.size)
            if take < valid_k:
                short_queries += 1

            top_sel = order[:take]
            out_ids[q_idx, :take] = cand_ids[top_sel]
            out_scores[q_idx, :take] = cand_scores[top_sel]

        self.last_avg_candidates = float(total_candidates) / float(num_q)
        self.last_short_result_rate = float(short_queries) / float(num_q)
        self.last_fallback_rate = float(fallback_queries) / float(num_q)
        return out_ids, out_scores

    def index_bytes(self) -> int:
        """Estimate in-memory byte footprint of hyperplanes, vectors, IDs, and buckets."""
        if self._corpus_vecs is None or self._ids is None or self._hyperplanes is None:
            return 0
        total = int(self._corpus_vecs.nbytes + self._ids.nbytes + self._hyperplanes.nbytes)
        if self._planes_T is not None:
            total += int(self._planes_T.nbytes)
        for table in self._tables:
            total += sys.getsizeof(table)
            for key, arr in table.items():
                total += sys.getsizeof(key) + int(arr.nbytes)
        return total

    def get_params(self) -> dict[str, Any]:
        return {
            "n_bits": self.n_bits,
            "n_tables": self.n_tables,
            "fallback": self.fallback,
            "seed": self.seed,
        }
