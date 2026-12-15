"""Distance/similarity metrics, L2 unit normalization, and pure-NumPy exact reference.

Role in pipeline:
    Member 1 exports raw, unnormalized `.npy` embeddings. Member 2 owns all
    metric-dependent vector preprocessing here (`unit_rows` and `preprocess_vectors`)
    without ever mutating caller input arrays in-place, and provides a standalone
    pure-NumPy exact scoring/ranking implementation for verification and small-set
    candidate reranking (e.g., inside LSH).

Mathematical equivalence under unit L2 normalization:
    When vectors u and v have unit L2 norm (||u||_2 = ||v||_2 = 1):
        1. Cosine similarity: cos(u, v) = (u . v) / (||u||_2 * ||v||_2) = u . v
        2. Dot product:       dot(u, v) = u . v
        3. Squared L2:        ||u - v||_2^2 = ||u||_2^2 + ||v||_2^2 - 2(u . v)
                                            = 2 - 2(u . v)
    Because `2 - 2s` is a strictly decreasing affine function of `s = u . v`,
    maximizing cosine similarity, maximizing dot product, and minimizing squared
    Euclidean distance produce identical neighbor rankings on unit-normalized vectors
    (up to floating-point rounding ties). On raw unnormalized vectors, vector
    magnitudes vary and the three metrics generally diverge.
"""

from __future__ import annotations

import numpy as np

from search.base import (
    finalize_query_results,
    validate_embeddings,
    validate_exclude_ids,
    validate_ids,
    validate_k,
)

VALID_METRICS: tuple[str, ...] = ("cosine", "dot", "euclidean")


def validate_metric(metric: str) -> str:
    """Validate and canonicalize a configured similarity/distance metric name."""
    if not isinstance(metric, str):
        raise TypeError(f"metric must be a string, got {type(metric).__name__}.")
    cleaned = metric.strip().lower()
    if cleaned not in VALID_METRICS:
        raise ValueError(
            f"Unsupported metric {metric!r}. Expected one of {VALID_METRICS}."
        )
    return cleaned


def is_higher_better(metric: str) -> bool:
    """Return True if larger scores indicate closer neighbors (cosine, dot)."""
    canonical = validate_metric(metric)
    return canonical in ("cosine", "dot")


def unit_rows(x: np.ndarray) -> np.ndarray:
    """Return a C-contiguous L2-normalized float32 copy of a 2D float32 matrix.

    Zero-vector policy:
        Any row with zero L2 norm has undefined direction on the unit hypersphere.
        Rather than dividing by zero (producing NaNs) or silently adding an
        arbitrary epsilon (distorting inner products), we explicitly raise a
        `ValueError` identifying the offending row indices.

    Args:
        x: Finite 2D `np.float32` array of shape `(N, d)`.

    Returns:
        New C-contiguous `np.float32` array of shape `(N, d)` with unit row norms.
    """
    validated = validate_embeddings(x, name="x")

    # Accumulate squared norms in float64 to prevent spurious float32 overflow or
    # underflow on very large/small finite coordinates before dividing.
    x64 = validated.astype(np.float64, copy=False)
    norms = np.linalg.norm(x64, axis=1, keepdims=True)

    zero_rows = np.flatnonzero(norms[:, 0] == 0.0)
    if zero_rows.size > 0:
        preview = zero_rows[:5].tolist()
        raise ValueError(
            f"Zero-norm vector(s) rejected by explicit zero-vector policy at row "
            f"indices {preview} (total={zero_rows.size})."
        )

    normalized = (x64 / norms).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise ValueError("Normalization overflowed to non-finite float32 values.")

    return np.ascontiguousarray(normalized, dtype=np.float32)


def preprocess_vectors(
    x: np.ndarray,
    metric: str,
    normalize: bool = True,
) -> np.ndarray:
    """Preprocess corpus or query embeddings according to metric and normalize flag.

    Frozen preprocessing rules:
        - `cosine`: ALWAYS unit-normalizes a copy (even if `normalize=False`,
          cosine similarity is strictly normalized inner product, never raw dot).
        - `dot`: unit-normalizes if `normalize=True`; otherwise copies raw vectors.
        - `euclidean`: unit-normalizes if `normalize=True`; otherwise copies raw vectors.

    Caller arrays are never mutated or aliased in the returned array.
    """
    canonical = validate_metric(metric)
    if canonical == "cosine" or bool(normalize):
        return unit_rows(x)

    validated = validate_embeddings(x)
    # Always return a fresh C-contiguous copy so downstream logic can never
    # accidentally mutate raw input buffers owned by callers.
    return np.array(validated, dtype=np.float32, copy=True, order="C")


def score_candidates(
    query_vec: np.ndarray,
    candidate_vecs: np.ndarray,
    metric: str,
) -> np.ndarray:
    """Score already-preprocessed `(M, d)` candidate vectors against one `(d,)` query.

    Args:
        query_vec: Preprocessed 1D `float32` query vector of shape `(d,)`.
        candidate_vecs: Preprocessed 2D `float32` candidate matrix of shape `(M, d)`.
        metric: One of `"cosine"`, `"dot"`, or `"euclidean"` (squared L2).

    Returns:
        1D `np.float32` array of shape `(M,)` containing pairwise scores.
    """
    canonical = validate_metric(metric)
    if candidate_vecs.shape[0] == 0:
        return np.empty((0,), dtype=np.float32)

    if canonical in ("cosine", "dot"):
        # Since vectors are already preprocessed (`unit_rows` applied for cosine
        # or when normalize=True), cosine and dot both reduce to inner product.
        return np.asarray(candidate_vecs @ query_vec, dtype=np.float32)

    # Squared Euclidean distance ||c - q||_2^2 computed directly by coordinate
    # subtraction to avoid catastrophic cancellation (`||c||^2 + ||q||^2 - 2 c.q`
    # can produce tiny negative numbers like -1e-7 when c == q).
    diff = candidate_vecs - query_vec[np.newaxis, :]
    sq_dist = np.einsum("ij,ij->i", diff, diff, optimize=True)
    return np.asarray(sq_dist, dtype=np.float32)


def exact_score_matrix(
    queries: np.ndarray,
    corpus: np.ndarray,
    metric: str = "cosine",
    normalize: bool = True,
    chunk_size: int = 128,
) -> np.ndarray:
    """Independent pure-NumPy pairwise score matrix of shape `(Q, N)` for testing.

    Computes exact `cosine`, `dot`, or squared `euclidean` scores between every
    query and corpus vector without touching FAISS.
    """
    canonical = validate_metric(metric)
    q_proc = preprocess_vectors(queries, metric=canonical, normalize=normalize)
    c_proc = preprocess_vectors(corpus, metric=canonical, normalize=normalize)
    if q_proc.shape[1] != c_proc.shape[1]:
        raise ValueError(
            f"Query dimension ({q_proc.shape[1]}) != corpus dimension ({c_proc.shape[1]})."
        )

    if canonical in ("cosine", "dot"):
        return np.asarray(q_proc @ c_proc.T, dtype=np.float32)

    num_q = q_proc.shape[0]
    num_c = c_proc.shape[0]
    dim = q_proc.shape[1]
    out = np.empty((num_q, num_c), dtype=np.float32)
    # Direct coordinate-wise differences (no ||q||^2+||c||^2-2qc cancellation), tiled
    # over queries AND corpus so the (q_block, c_block, d) temporary stays bounded
    # (~32 MB) instead of chunk_size * N * d floats (13 GB at N=100k).
    max_elems = 8_000_000
    q_block = max(1, min(chunk_size, num_q))
    c_block = max(1, min(num_c, max_elems // max(1, q_block * dim)))
    for qs in range(0, num_q, q_block):
        qe = min(qs + q_block, num_q)
        for cs in range(0, num_c, c_block):
            ce = min(cs + c_block, num_c)
            diff = q_proc[qs:qe, np.newaxis, :] - c_proc[np.newaxis, cs:ce, :]
            out[qs:qe, cs:ce] = np.sum(diff * diff, axis=2, dtype=np.float32)
    return out


def exact_topk_numpy(
    queries: np.ndarray,
    corpus: np.ndarray,
    corpus_ids: np.ndarray,
    k: int = 10,
    metric: str = "cosine",
    normalize: bool = True,
    exclude_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Full-sort pure-NumPy exact top-k reference satisfying the `SearchIndex` contract."""
    valid_k = validate_k(k)
    valid_ids = validate_ids(corpus_ids, expected_len=corpus.shape[0], name="corpus_ids")
    scores_mat = exact_score_matrix(
        queries=queries,
        corpus=corpus,
        metric=metric,
        normalize=normalize,
    )
    num_q = scores_mat.shape[0]
    valid_exclude = (
        validate_exclude_ids(exclude_ids, num_q) if exclude_ids is not None else None
    )

    tiled_ids = np.broadcast_to(valid_ids[np.newaxis, :], scores_mat.shape).copy()
    out_ids, out_scores, _ = finalize_query_results(
        raw_ids=tiled_ids,
        raw_scores=scores_mat,
        k=valid_k,
        higher_is_better=is_higher_better(metric),
        exclude_ids=valid_exclude,
    )
    return out_ids, out_scores
