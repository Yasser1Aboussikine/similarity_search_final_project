"""Unit tests for `search.metrics`: hand-calculated scores, unit_rows, equivalence & divergence."""

from __future__ import annotations

import numpy as np
import pytest

from search.flat import FlatIndex
from search.metrics import (
    exact_score_matrix,
    exact_topk_numpy,
    preprocess_vectors,
    unit_rows,
)


def test_hand_calculated_cosine_dot_and_euclidean_scores() -> None:
    """Verify exact numerical match against pen-and-paper Cosine, Dot, and L2 scores."""
    # Query q = [3, 4] has norm 5 -> unit q = [0.6, 0.8].
    query = np.array([[3.0, 4.0]], dtype=np.float32)
    # Corpus:
    #   c0 = [3, 4]  (norm 5 -> unit [0.6, 0.8])
    #   c1 = [4, 3]  (norm 5 -> unit [0.8, 0.6])
    #   c2 = [0, 10] (norm 10 -> unit [0.0, 1.0])
    corpus = np.array(
        [
            [3.0, 4.0],
            [4.0, 3.0],
            [0.0, 10.0],
        ],
        dtype=np.float32,
    )

    # 1. Raw Dot Product: [3*3+4*4=25, 3*4+4*3=24, 3*0+4*10=40]
    raw_dot = exact_score_matrix(query, corpus, metric="dot", normalize=False)
    np.testing.assert_allclose(raw_dot, [[25.0, 24.0, 40.0]], rtol=1e-6, atol=1e-6)

    # 2. Raw Squared Euclidean Distance:
    #    ||[3,4]-[3,4]||^2 = 0
    #    ||[3,4]-[4,3]||^2 = 1 + 1 = 2
    #    ||[3,4]-[0,10]||^2 = 9 + 36 = 45
    raw_l2 = exact_score_matrix(query, corpus, metric="euclidean", normalize=False)
    np.testing.assert_allclose(raw_l2, [[0.0, 2.0, 45.0]], rtol=1e-6, atol=1e-6)

    # 3. Cosine Similarity (must unit-normalize even when normalize=False!):
    #    [0.6*0.6 + 0.8*0.8 = 1.0, 0.6*0.8 + 0.8*0.6 = 0.96, 0.6*0 + 0.8*1 = 0.8]
    for norm_flag in (True, False):
        cos_scores = exact_score_matrix(query, corpus, metric="cosine", normalize=norm_flag)
        np.testing.assert_allclose(
            cos_scores, [[1.0, 0.96, 0.80]], rtol=1e-6, atol=1e-6
        )

    # 4. Unit-Normalized Squared L2: ||u - v||^2 = 2 - 2*cos(u, v) = [0.0, 0.08, 0.40]
    norm_l2 = exact_score_matrix(query, corpus, metric="euclidean", normalize=True)
    np.testing.assert_allclose(norm_l2, [[0.0, 0.08, 0.40]], rtol=1e-5, atol=1e-6)


def test_unit_rows_preserves_caller_array_and_enforces_zero_vector_policy() -> None:
    """unit_rows must never mutate inputs in-place and must reject zero-norm rows."""
    raw = np.array([[3.0, 4.0], [-5.0, 12.0]], dtype=np.float32)
    snapshot = raw.copy()

    normed = unit_rows(raw)
    np.testing.assert_array_equal(raw, snapshot)
    assert normed.dtype == np.float32
    assert normed.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(np.linalg.norm(normed, axis=1), [1.0, 1.0], atol=1e-6)

    withZero = np.array([[1.0, 2.0], [0.0, 0.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="Zero-norm"):
        unit_rows(withZero)

    withNan = np.array([[1.0, np.nan]], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        unit_rows(withNan)

    wrongDtype = np.array([[1.0, 2.0]], dtype=np.float64)
    with pytest.raises(ValueError, match="float32"):
        unit_rows(wrongDtype)


def test_normalized_exact_rankings_agree_across_all_three_metrics() -> None:
    """Under unit L2 normalization, Cosine, Dot, and Squared L2 must rank identically."""
    rng = np.random.default_rng(123)
    # Test both 256-d (neural) and 300-d (GloVe BoW) to verify zero dimension hardcoding.
    for dim in (256, 300):
        corpus = (rng.standard_normal((150, dim)) * rng.uniform(0.3, 5.0, (150, 1))).astype(
            np.float32
        )
        queries = (rng.standard_normal((20, dim)) * rng.uniform(0.3, 5.0, (20, 1))).astype(
            np.float32
        )
        ids = 1000 + 2 * np.arange(150, dtype=np.int64)

        rankings: dict[str, np.ndarray] = {}
        for metric in ("cosine", "dot", "euclidean"):
            idx = FlatIndex(metric=metric, normalize=True)
            idx.build(corpus, ids)
            top_ids, _ = idx.search(queries, k=10)
            rankings[metric] = top_ids

        np.testing.assert_array_equal(rankings["cosine"], rankings["dot"])
        np.testing.assert_array_equal(rankings["cosine"], rankings["euclidean"])


def test_raw_vectors_diverge_across_cosine_dot_and_euclidean() -> None:
    """On unnormalized vectors with heterogeneous magnitudes, the 3 metrics must diverge."""
    query = np.array([[1.0, 0.0]], dtype=np.float32)
    # ID 10: perfectly aligned direction [0.9, 0.0] -> best for Cosine (cos=1.0) & L2 (dist=0.01)
    # ID 20: slightly rotated huge vector [50.0, 50.0] -> best for raw Dot (dot=50.0)
    # ID 30: exact match on x with tiny y offset [1.0, 0.05] -> closest in raw L2 (dist=0.0025),
    #        while slightly lower cosine (0.99875) than ID 10 (1.0)!
    corpus = np.array(
        [
            [0.9, 0.0],
            [50.0, 50.0],
            [1.0, 0.05],
        ],
        dtype=np.float32,
    )
    ids = np.array([10, 20, 30], dtype=np.int64)

    cos_ids, _ = exact_topk_numpy(query, corpus, ids, k=3, metric="cosine", normalize=False)
    dot_ids, _ = exact_topk_numpy(query, corpus, ids, k=3, metric="dot", normalize=False)
    euc_ids, _ = exact_topk_numpy(query, corpus, ids, k=3, metric="euclidean", normalize=False)

    # Top-1 winner differs across all three metrics on raw vectors:
    assert cos_ids[0, 0] == 10
    assert dot_ids[0, 0] == 20
    assert euc_ids[0, 0] == 30
    assert not np.array_equal(cos_ids, dot_ids)
    assert not np.array_equal(cos_ids, euc_ids)
    assert not np.array_equal(dot_ids, euc_ids)


def test_preprocess_vectors_cosine_always_normalizes() -> None:
    """Cosine preprocessing must always unit-normalize even when normalize=False."""
    x = np.array([[6.0, 8.0]], dtype=np.float32)
    out = preprocess_vectors(x, metric="cosine", normalize=False)
    np.testing.assert_allclose(out, [[0.6, 0.8]], atol=1e-6)
