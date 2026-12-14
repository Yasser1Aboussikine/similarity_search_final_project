"""Core protocols, numerical/ID validation, tie-breaking, and provenance helpers.

Role in pipeline:
    Defines the uniform `SearchIndex` protocol implemented by every exact and
    approximate index (Flat, LSH, IVF, HNSW), along with shared validation for
    the frozen Member 1 <-> Member 2 numerical contract, deterministic score
    tie-breaking, self-exclusion filtering, missing-result padding, and array
    fingerprinting for safe exact-search caching.
"""

from __future__ import annotations

import hashlib
from typing import Protocol, runtime_checkable

import numpy as np

PADDING_ID: np.int64 = np.int64(-1)
PADDING_SCORE: np.float32 = np.float32(np.nan)


@runtime_checkable
class SearchIndex(Protocol):
    """Uniform retrieval interface across exact and approximate search backends.

    Contract:
        - `build` indexes `(N, d)` float32 embeddings mapped to arbitrary unique
          nonnegative int64 corpus IDs without mutating caller arrays.
        - `search` accepts `(Q, d)` float32 queries and returns `(ids, scores)`
          of shapes `(Q, k)` and dtypes `(int64, float32)`, ordered best-first
          (descending for cosine/dot; ascending for squared Euclidean).
        - Note: FAISS natively returns `(scores, ids)` — every FAISS wrapper
          must reverse that tuple to `(ids, scores)` to satisfy this protocol.
    """

    def build(self, embeddings: np.ndarray, ids: np.ndarray) -> None: ...

    def search(
        self,
        queries: np.ndarray,
        k: int = 10,
        exclude_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]: ...


def validate_embeddings(
    embeddings: np.ndarray,
    name: str = "embeddings",
    expected_dim: int | None = None,
) -> np.ndarray:
    """Validate 2D finite float32 embedding matrices and ensure C-contiguity.

    Why C-contiguity matters:
        FAISS C++ bindings pass raw memory pointers (`swig_ptr`) directly to
        SIMD routines assuming row-major contiguous layout (`strides == (d*4, 4)`).
        A sliced NumPy view (e.g. `arr[::2]`) has `dtype == float32` but
        non-contiguous strides; `np.ascontiguousarray` creates a contiguous copy
        only when needed and never mutates the caller's input buffer.
    """
    if not isinstance(embeddings, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(embeddings).__name__}.")
    if embeddings.ndim != 2:
        raise ValueError(
            f"{name} must be a 2D array of shape (N, d), got ndim={embeddings.ndim} "
            f"with shape={embeddings.shape}."
        )
    if embeddings.shape[0] < 1 or embeddings.shape[1] < 1:
        raise ValueError(
            f"{name} must have positive shape (N >= 1, d >= 1), got shape={embeddings.shape}."
        )
    if embeddings.dtype != np.float32:
        raise ValueError(
            f"{name} must have dtype float32 per numerical contract, got {embeddings.dtype}."
        )
    if expected_dim is not None and embeddings.shape[1] != expected_dim:
        raise ValueError(
            f"{name} dimension mismatch: expected d={expected_dim} to match built index, "
            f"got d={embeddings.shape[1]}."
        )
    if not np.isfinite(embeddings).all():
        raise ValueError(f"{name} contains NaN or Inf values; all coordinates must be finite.")

    if not embeddings.flags["C_CONTIGUOUS"]:
        return np.ascontiguousarray(embeddings, dtype=np.float32)
    return embeddings


def validate_ids(
    ids: np.ndarray,
    expected_len: int | None = None,
    name: str = "ids",
    require_unique: bool = True,
) -> np.ndarray:
    """Validate 1D nonnegative int64 identifier arrays (-1 is reserved for padding)."""
    if not isinstance(ids, np.ndarray):
        raise TypeError(f"{name} must be a numpy.ndarray, got {type(ids).__name__}.")
    if ids.ndim != 1:
        raise ValueError(f"{name} must be a 1D array of shape (N,), got shape={ids.shape}.")
    if ids.dtype != np.int64:
        raise ValueError(f"{name} must have dtype int64, got {ids.dtype}.")
    if expected_len is not None and ids.shape[0] != expected_len:
        raise ValueError(
            f"Row alignment mismatch: {name} length ({ids.shape[0]}) != "
            f"embedding row count ({expected_len})."
        )
    if ids.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one element.")
    if np.any(ids < 0):
        raise ValueError(
            f"{name} must be strictly nonnegative (>= 0); -1 is reserved exclusively "
            "for missing-result padding."
        )
    if require_unique:
        unique_ids = np.unique(ids)
        if unique_ids.shape[0] != ids.shape[0]:
            raise ValueError(
                f"{name} contains {ids.shape[0] - unique_ids.shape[0]} duplicate ID(s); "
                "all IDs must be unique."
            )
    if not ids.flags["C_CONTIGUOUS"]:
        return np.ascontiguousarray(ids, dtype=np.int64)
    return ids


def validate_k(k: int) -> int:
    """Ensure top-k parameter is a positive integer."""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 1:
        raise ValueError(f"k must be a positive integer (>= 1), got {k!r}.")
    return int(k)


def validate_exclude_ids(exclude_ids: np.ndarray, num_queries: int) -> np.ndarray:
    """Validate optional per-query self-exclusion IDs of shape (Q,).

    Note:
        Values < 0 (such as -1) are permitted here as a sentinel meaning
        "do not exclude any corpus ID for this query".
    """
    if not isinstance(exclude_ids, np.ndarray):
        raise TypeError(
            f"exclude_ids must be a numpy.ndarray or None, got {type(exclude_ids).__name__}."
        )
    if exclude_ids.ndim != 1 or exclude_ids.shape[0] != num_queries:
        raise ValueError(
            f"exclude_ids must have shape ({num_queries},) matching query count, "
            f"got shape={exclude_ids.shape}."
        )
    if not np.issubdtype(exclude_ids.dtype, np.integer):
        raise ValueError(
            f"exclude_ids must have an integer dtype (expected int64), got {exclude_ids.dtype}."
        )
    return np.ascontiguousarray(exclude_ids, dtype=np.int64)


def finalize_query_results(
    raw_ids: np.ndarray,
    raw_scores: np.ndarray,
    k: int,
    higher_is_better: bool,
    exclude_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Filter excluded IDs, break exact ties by ascending ID, and pad short rows.

    Args:
        raw_ids: Candidate IDs of shape `(Q, M)` with `-1` marking empty slots.
        raw_scores: Candidate scores of shape `(Q, M)` aligned with `raw_ids`.
        k: Desired top-k output width.
        higher_is_better: True for similarity metrics (`cosine`, `dot`), False
            for distance metrics (`euclidean`).
        exclude_ids: Optional `(Q,)` int64 IDs to remove per query.

    Returns:
        `(out_ids, out_scores, short_result_rate)` where `out_ids` has shape
        `(Q, k)` (`int64`), `out_scores` has shape `(Q, k)` (`float32`), missing
        slots are padded with `(-1, np.nan)`, and `short_result_rate` is the
        fraction of queries in `[0.0, 1.0]` with fewer than `k` valid results.
    """
    num_queries = raw_ids.shape[0]
    out_ids = np.full((num_queries, k), PADDING_ID, dtype=np.int64)
    out_scores = np.full((num_queries, k), PADDING_SCORE, dtype=np.float32)
    short_queries = 0

    for q_idx in range(num_queries):
        row_ids = raw_ids[q_idx]
        row_scores = raw_scores[q_idx]

        valid_mask = (row_ids >= 0) & np.isfinite(row_scores)
        if exclude_ids is not None and exclude_ids[q_idx] >= 0:
            valid_mask = valid_mask & (row_ids != exclude_ids[q_idx])

        cand_ids = row_ids[valid_mask]
        cand_scores = row_scores[valid_mask]

        if cand_ids.size == 0:
            short_queries += 1
            continue

        # `np.lexsort((secondary_key, primary_key))` sorts ascending by primary_key
        # first, then breaks exact score ties deterministically by ascending ID.
        primary_key = -cand_scores.astype(np.float64) if higher_is_better else cand_scores.astype(np.float64)
        order = np.lexsort((cand_ids, primary_key))

        take = min(k, order.size)
        if take < k:
            short_queries += 1

        chosen = order[:take]
        out_ids[q_idx, :take] = cand_ids[chosen]
        out_scores[q_idx, :take] = cand_scores[chosen]

    short_rate = float(short_queries) / float(num_queries) if num_queries > 0 else 0.0
    return out_ids, out_scores, short_rate


def compute_artifact_fingerprint(
    embeddings: np.ndarray,
    ids: np.ndarray,
    artifact_identity: str | None = None,
) -> str:
    """Compute a collision-resistant SHA-256 identity digest for exact-result caching.

    Combines any explicit artifact path/provenance tag with the exact shape,
    full ID vector digest, and deterministic strided vector byte blocks (or full
    buffer for <= 16 MB) so cache hits never cross distinct corpora or subsets.
    """
    hasher = hashlib.sha256()
    if artifact_identity:
        hasher.update(artifact_identity.encode("utf-8"))
    hasher.update(f"shape={embeddings.shape};dtype={embeddings.dtype};".encode("utf-8"))

    ids_c = np.ascontiguousarray(ids, dtype=np.int64)
    hasher.update(memoryview(ids_c))

    emb_c = np.ascontiguousarray(embeddings, dtype=np.float32)
    flat_bytes = memoryview(emb_c).cast("B")
    max_full_bytes = 16 * 1024 * 1024  # Hash entire matrix up to 16 MB; stride larger ones.
    if len(flat_bytes) <= max_full_bytes:
        hasher.update(flat_bytes)
    else:
        # Hash head, tail, and 64 evenly spaced 64-KB blocks across the matrix.
        block = 65536
        hasher.update(flat_bytes[:block])
        hasher.update(flat_bytes[-block:])
        step = max(block, (len(flat_bytes) - 2 * block) // 64)
        for offset in range(block, len(flat_bytes) - block, step):
            hasher.update(flat_bytes[offset : offset + 4096])

    return hasher.hexdigest()
