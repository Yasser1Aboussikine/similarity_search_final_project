"""Unit tests for `search.evaluation`: ANN Recall@k, Semantic Recall@k, and ddof=1 stats."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from search.evaluation import (
    aggregate_seed_dataframe,
    ann_recall_at_k,
    format_mean_std,
    semantic_recall_at_k,
    summarize_seed_values,
)


def test_ann_recall_at_k_known_overlap_and_padding() -> None:
    """Verify exact |A_k(q) ∩ E_k(q)| / |E_k(q)| computation ignoring -1 padding."""
    # Query 0: 4 of 4 match -> 1.0
    # Query 1: 2 of 4 match -> 0.5
    # Query 2: short exact corpus (2 valid items + -1 padding), 1 match -> 1/2 = 0.5
    exact = np.array(
        [
            [10, 20, 30, 40],
            [100, 200, 300, 400],
            [500, 600, -1, -1],
        ],
        dtype=np.int64,
    )
    found = np.array(
        [
            [40, 30, 20, 10],
            [100, 999, 300, -1],
            [600, -1, -1, -1],
        ],
        dtype=np.int64,
    )
    recall = ann_recall_at_k(found, exact, k=4)
    assert recall == pytest.approx((1.0 + 0.5 + 0.5) / 3.0)


def test_semantic_recall_at_k_filters_to_eligible_corpus_and_counts_excluded() -> None:
    """Verify subset-aware ground-truth filtering and excluded query counting."""
    query_ids = np.array([1, 2, 3, 4], dtype=np.int64)
    eligible_corpus_ids = np.array([10, 20, 30, 40, 50], dtype=np.int64)

    # qid 1: positives [10, 20, 9999] -> eligible G(1) = {10, 20}. Found has {10} -> 1/2 = 0.5
    # qid 2: positives [8888] -> none in eligible_corpus_ids -> EXCLUDED!
    # qid 3: positives [30, 40] -> eligible G(3) = {30, 40}. Found has {30, 40} -> 2/2 = 1.0
    # qid 4: absent from ground_truth -> EXCLUDED!
    ground_truth = {
        1: [10, 20, 9999],
        2: [8888],
        3: [30, 40],
    }
    found = np.array(
        [
            [10, 50, -1],
            [20, 30, 40],
            [40, 30, 10],
            [10, 20, 30],
        ],
        dtype=np.int64,
    )

    sem_recall, excluded = semantic_recall_at_k(
        found=found,
        query_ids=query_ids,
        ground_truth=ground_truth,
        eligible_corpus_ids=eligible_corpus_ids,
        k=3,
    )
    assert excluded == 2
    assert sem_recall == pytest.approx((0.5 + 1.0) / 2.0)


def test_three_seed_aggregation_uses_sample_std_ddof_1() -> None:
    """3-seed mean ± std must use Bessel-corrected sample std (`ddof=1`)."""
    # Values [0.80, 0.85, 0.90]: mean = 0.85; sample variance = (0.0025 + 0 + 0.0025) / 2 = 0.0025 -> std = 0.05
    vals = [0.80, 0.85, 0.90]
    stats = summarize_seed_values(vals)
    assert stats["mean"] == pytest.approx(0.85)
    assert stats["std"] == pytest.approx(0.05)
    assert format_mean_std(vals, precision=2) == "0.85 ± 0.05"

    df = pd.DataFrame(
        {
            "encoder": ["lstm", "lstm", "lstm"],
            "seed": [42, 43, 44],
            "ann_recall_at_10": vals,
        }
    )
    agg = aggregate_seed_dataframe(df, group_cols=["encoder"], metric_cols=["ann_recall_at_10"])
    assert agg.loc[0, "num_seeds"] == 3
    assert agg.loc[0, "ann_recall_at_10_mean"] == pytest.approx(0.85)
    assert agg.loc[0, "ann_recall_at_10_std"] == pytest.approx(0.05)
