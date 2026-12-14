"""Acceptance tests for Flat, LSH, IVF, HNSW indexes and YAML factory."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Callable

import numpy as np
import pytest

from search.base import SearchIndex
from search.factory import build_index_from_config
from search.flat import ExactResultCache, FlatIndex
from search.hnsw import HNSWIndex
from search.ivf import IVFIndex
from search.lsh import LSHIndex
from search.metrics import exact_topk_numpy

IndexFactory = Callable[[str, bool], SearchIndex]

ALL_INDEX_FACTORIES: list[tuple[str, IndexFactory]] = [
    ("flat", lambda m, n: FlatIndex(metric=m, normalize=n)),
    ("lsh", lambda m, n: LSHIndex(n_bits=8, n_tables=12, metric=m, normalize=n, seed=42)),
    ("ivf", lambda m, n: IVFIndex(nlist=8, nprobe=4, metric=m, normalize=n, seed=42)),
    ("hnsw", lambda m, n: HNSWIndex(M=16, ef_construction=100, ef_search=32, metric=m, normalize=n)),
]


@pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
@pytest.mark.parametrize("normalize", [True, False])
def test_flat_matches_independent_numpy_reference(metric: str, normalize: bool) -> None:
    """FlatIndex must match independent NumPy full-sort reference across all metrics."""
    rng = np.random.default_rng(77)
    corpus = (rng.standard_normal((120, 48)) * rng.uniform(0.5, 2.5, (120, 1))).astype(np.float32)
    queries = (rng.standard_normal((15, 48)) * rng.uniform(0.5, 2.5, (15, 1))).astype(np.float32)
    ids = 5000 + 3 * np.arange(120, dtype=np.int64)

    expected_ids, expected_scores = exact_topk_numpy(
        queries, corpus, ids, k=10, metric=metric, normalize=normalize
    )

    flat = FlatIndex(metric=metric, normalize=normalize)
    flat.build(corpus, ids)
    got_ids, got_scores = flat.search(queries, k=10)

    np.testing.assert_array_equal(got_ids, expected_ids)
    np.testing.assert_allclose(got_scores, expected_scores, rtol=1e-5, atol=1e-5)


def test_flat_tie_breaking_by_ascending_id() -> None:
    """Exact score ties must break deterministically by ascending int64 corpus ID."""
    corpus = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    # Intentionally pass tied vectors in descending ID order to verify tie-break logic.
    ids = np.array([900, 300, 100, 50], dtype=np.int64)
    query = np.array([[1.0, 0.0]], dtype=np.float32)

    flat = FlatIndex(metric="cosine", normalize=True)
    flat.build(corpus, ids)
    got_ids, _ = flat.search(query, k=2)
    np.testing.assert_array_equal(got_ids, [[100, 300]])


def test_exact_result_cache_hits_and_invalidates_on_any_key_change() -> None:
    """ExactResultCache must hit on identical keys and recompute whenever any key changes."""
    rng = np.random.default_rng(9)
    corpus = rng.standard_normal((60, 16)).astype(np.float32)
    ids = 1000 + 2 * np.arange(60, dtype=np.int64)
    queries = rng.standard_normal((5, 16)).astype(np.float32)

    cache = ExactResultCache()
    ids1, _ = cache.get_or_compute(
        corpus, ids, queries, k=5, metric="cosine", normalize=True, artifact_identity="bundleA"
    )
    assert cache.misses == 1 and cache.hits == 0

    ids2, _ = cache.get_or_compute(
        corpus, ids, queries, k=5, metric="cosine", normalize=True, artifact_identity="bundleA"
    )
    assert cache.misses == 1 and cache.hits == 1
    np.testing.assert_array_equal(ids1, ids2)

    # Mutate each key axis one by one and confirm cache miss every time:
    _ = cache.get_or_compute(
        corpus, ids, queries, k=5, metric="cosine", normalize=True, artifact_identity="bundleB"
    )
    assert cache.misses == 2
    _ = cache.get_or_compute(
        corpus[:40], ids[:40], queries, k=5, metric="cosine", normalize=True, artifact_identity="bundleA"
    )
    assert cache.misses == 3
    _ = cache.get_or_compute(
        corpus, ids, queries, k=5, metric="euclidean", normalize=True, artifact_identity="bundleA"
    )
    assert cache.misses == 4
    _ = cache.get_or_compute(
        corpus, ids, queries, k=5, metric="dot", normalize=False, artifact_identity="bundleA"
    )
    assert cache.misses == 5
    _ = cache.get_or_compute(
        corpus, ids, queries, k=8, metric="cosine", normalize=True, artifact_identity="bundleA"
    )
    assert cache.misses == 6


def test_lsh_pure_numpy_reproducibility_dedup_and_sparse_buckets() -> None:
    """LSH must use zero FAISS imports, produce reproducible hashes, dedup, and handle empty buckets."""
    lsh_source = Path(__file__).resolve().parents[1] / "lsh.py"
    tree = ast.parse(lsh_source.read_text(encoding="utf-8"))
    imported_names = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "faiss" not in imported_names, "search/lsh.py must NOT import faiss!"

    rng = np.random.default_rng(11)
    corpus = rng.standard_normal((80, 32)).astype(np.float32)
    ids = 2000 + 5 * np.arange(80, dtype=np.int64)
    queries = corpus[:6].copy()

    lsh_a = LSHIndex(n_bits=10, n_tables=8, metric="cosine", seed=99)
    lsh_b = LSHIndex(n_bits=10, n_tables=8, metric="cosine", seed=99)
    lsh_a.build(corpus, ids)
    lsh_b.build(corpus, ids)

    ids_a, scores_a = lsh_a.search(queries, k=5)
    ids_b, scores_b = lsh_b.search(queries, k=5)
    np.testing.assert_array_equal(ids_a, ids_b)
    np.testing.assert_allclose(scores_a, scores_b)

    # Zero duplicate valid IDs in any query's result list:
    for row in ids_a:
        valid = row[row >= 0]
        assert valid.size == np.unique(valid).size

    # Sparse / empty bucket stress test: 32 bits on 5 corpus points -> buckets have <= 1 item,
    # and orthogonal queries hit empty buckets without crashing.
    sparse_lsh = LSHIndex(n_bits=32, n_tables=2, metric="cosine", fallback="none", seed=7)
    sparse_lsh.build(corpus[:5], ids[:5])
    unseen_q = rng.standard_normal((4, 32)).astype(np.float32)
    s_ids, s_scores = sparse_lsh.search(unseen_q, k=5)
    assert s_ids.shape == (4, 5)
    assert sparse_lsh.last_short_result_rate == 1.0
    # Missing slots must be (-1, NaN)
    assert np.all(np.isnan(s_scores[s_ids == -1]))

    # Explicit `fallback="exact"` recovers all 5 corpus candidates and records fallback telemetry:
    fb_lsh = LSHIndex(n_bits=32, n_tables=2, metric="cosine", fallback="exact", seed=7)
    fb_lsh.build(corpus[:5], ids[:5])
    fb_ids, fb_scores = fb_lsh.search(unseen_q, k=5)
    assert np.all(fb_ids >= 0)
    assert np.all(np.isfinite(fb_scores))
    assert fb_lsh.total_fallback_queries == 4


def test_ivf_with_nprobe_equal_nlist_matches_flat() -> None:
    """When nprobe == nlist, IVF probes all Voronoi cells and must match exact Flat."""
    rng = np.random.default_rng(2026)
    corpus = rng.standard_normal((400, 32)).astype(np.float32)
    ids = 1000 + 2 * np.arange(400, dtype=np.int64)
    queries = rng.standard_normal((25, 32)).astype(np.float32)

    for metric in ("cosine", "euclidean"):
        flat = FlatIndex(metric=metric, normalize=True)
        flat.build(corpus, ids)
        flat_ids, flat_scores = flat.search(queries, k=10)

        ivf = IVFIndex(nlist=8, nprobe=8, metric=metric, normalize=True, seed=42)
        ivf.build(corpus, ids)
        ivf_ids, ivf_scores = ivf.search(queries, k=10)

        np.testing.assert_array_equal(ivf_ids, flat_ids)
        np.testing.assert_allclose(ivf_scores, flat_scores, rtol=1e-5, atol=1e-5)


def test_hnsw_valid_ids_score_orientation_no_duplicates_and_ef_guard() -> None:
    """HNSW must return unique valid IDs, properly oriented scores, and enforce efSearch >= k."""
    rng = np.random.default_rng(314)
    corpus = rng.standard_normal((300, 64)).astype(np.float32)
    ids = 10_000 + 7 * np.arange(300, dtype=np.int64)
    queries = corpus[:12] + 0.05 * rng.standard_normal((12, 64)).astype(np.float32)
    id_set = set(ids.tolist())

    # Initialize with small ef_search=4, then query with k=10 to test efSearch >= k enforcement.
    for metric, descending in (("cosine", True), ("euclidean", False)):
        hnsw = HNSWIndex(M=16, ef_construction=100, ef_search=4, metric=metric, normalize=True)
        hnsw.build(corpus, ids)
        got_ids, got_scores = hnsw.search(queries, k=10)

        assert got_ids.shape == (12, 10)
        assert got_scores.shape == (12, 10)
        for q_row_ids, q_row_scores in zip(got_ids, got_scores):
            assert len(set(q_row_ids.tolist())) == 10  # Zero duplicate IDs
            assert set(q_row_ids.tolist()).issubset(id_set)
            diffs = np.diff(q_row_scores)
            if descending:
                assert np.all(diffs <= 1e-6)
            else:
                assert np.all(diffs >= -1e-6)


@pytest.mark.parametrize("index_name,make_index", ALL_INDEX_FACTORIES)
def test_all_four_indexes_shared_contract_edge_cases(
    index_name: str, make_index: IndexFactory
) -> None:
    """Every SearchIndex must handle non-contiguous IDs, exclude_ids, padding, zero vectors, and bad dims."""
    rng = np.random.default_rng(55)
    corpus = rng.standard_normal((20, 32)).astype(np.float32)
    raw_snapshot = corpus.copy()
    # Non-contiguous large int64 IDs (never 0..19!)
    ids = np.array([1000 + 13 * i for i in range(20)], dtype=np.int64)

    idx = make_index("cosine", True)
    if index_name == "ivf":
        idx.build(corpus, ids)
    else:
        idx.build(corpus, ids)

    # Input immutability check
    np.testing.assert_array_equal(corpus, raw_snapshot)

    # 1. Self-exclusion: querying exact corpus vectors [0, 1, 2] while excluding their own IDs
    q_self = corpus[:3].copy()
    ex_ids = ids[:3].copy()
    res_ids, res_scores = idx.search(q_self, k=5, exclude_ids=ex_ids)
    assert res_ids.shape == (3, 5)
    assert res_ids.dtype == np.int64
    assert res_scores.dtype == np.float32
    for row_idx in range(3):
        assert ex_ids[row_idx] not in res_ids[row_idx]
        # Verify returned valid IDs belong strictly to `ids` (no 0..19 row offsets!)
        valid = res_ids[row_idx][res_ids[row_idx] >= 0]
        assert set(valid.tolist()).issubset(set(ids.tolist()))

    # 2. Fewer than k eligible items -> (-1, np.nan) padding
    tiny_corpus = corpus[:3].copy()
    tiny_ids = ids[:3].copy()
    tiny_idx = make_index("cosine", True)
    if index_name == "ivf":
        with pytest.warns(UserWarning, match="clamping effective nlist"):
            tiny_idx.build(tiny_corpus, tiny_ids)
    else:
        tiny_idx.build(tiny_corpus, tiny_ids)

    pad_ids, pad_scores = tiny_idx.search(
        tiny_corpus[:2].copy(), k=5, exclude_ids=tiny_ids[:2].copy()
    )
    assert pad_ids.shape == (2, 5)
    # At most 2 eligible items remain per query; columns 2..4 MUST be padded (-1, NaN)
    np.testing.assert_array_equal(pad_ids[:, 2:], -1)
    assert np.all(np.isnan(pad_scores[:, 2:]))

    # 3. Zero-vector rejection on build() and search()
    bad_corpus = corpus.copy()
    bad_corpus[4] = 0.0
    with pytest.raises(ValueError, match="Zero-norm"):
        make_index("cosine", True).build(bad_corpus, ids)

    bad_query = np.zeros((1, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="Zero-norm"):
        idx.search(bad_query, k=3)

    # 4. Invalid dimensions rejection (1D, 3D, mismatched query d)
    with pytest.raises(ValueError):
        make_index("cosine", True).build(corpus[0], ids[:1])
    with pytest.raises(ValueError):
        idx.search(rng.standard_normal((2, 16)).astype(np.float32), k=3)


def test_yaml_factory_zero_code_edit_index_and_metric_swaps() -> None:
    """Switching search.index or search.metric via YAML overrides swaps backend cleanly."""
    expected_types = {
        "flat": FlatIndex,
        "lsh": LSHIndex,
        "ivf": IVFIndex,
        "hnsw": HNSWIndex,
    }
    for name, cls in expected_types.items():
        for metric in ("cosine", "dot", "euclidean"):
            idx = build_index_from_config(
                "configs/default.yaml",
                overrides=[f"search.index={name}", f"search.metric={metric}"],
            )
            assert isinstance(idx, cls)
            assert isinstance(idx, SearchIndex)
            assert idx.metric == metric
