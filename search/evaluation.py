"""Retrieval quality metrics (ANN Recall@k, Semantic Recall@k) and multi-seed stats.

Role in pipeline:
    Separates *algorithmic approximation error* (`ann_recall_at_k`: how faithfully
    an ANN index recovers the exact Flat top-k geometric neighbors) from *end-to-end
    representation quality* (`semantic_recall_at_k`: how many true duplicate/paraphrase
    question IDs appear in the retrieved top-k). Also provides multi-seed aggregation
    (`seeds = [42, 43, 44]`) reporting sample mean ± sample standard deviation (`ddof=1`).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from search.base import validate_k

DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)


def ann_recall_at_k(
    found: np.ndarray,
    exact: np.ndarray,
    k: int = 10,
) -> float:
    """Compute mean `|A_k(q) ∩ E_k(q)| / |E_k(q)|` across queries, ignoring `-1` padding.

    Args:
        found: Retrieved IDs of shape `(Q, >=k)` (`int64`), `-1` for missing slots.
        exact: Exact Flat IDs of shape `(Q, >=k)` (`int64`), `-1` for missing slots.
        k: Cutoff rank `k >= 1`.

    Returns:
        Mean ANN Recall@k in `[0.0, 1.0]` across queries that have at least one
        valid (`>= 0`) exact neighbor (`nan` only if zero queries have valid exact IDs).
    """
    valid_k = validate_k(k)
    found_arr = np.asarray(found, dtype=np.int64)
    exact_arr = np.asarray(exact, dtype=np.int64)

    if found_arr.ndim != 2 or exact_arr.ndim != 2:
        raise ValueError(
            f"found and exact must be 2D arrays, got {found_arr.shape} and {exact_arr.shape}."
        )
    if found_arr.shape[0] != exact_arr.shape[0]:
        raise ValueError(
            f"Query count mismatch: found has {found_arr.shape[0]} rows vs "
            f"exact {exact_arr.shape[0]} rows."
        )
    if found_arr.shape[1] < valid_k or exact_arr.shape[1] < valid_k:
        raise ValueError(
            f"found ({found_arr.shape[1]}) and exact ({exact_arr.shape[1]}) must "
            f"have at least k={valid_k} columns."
        )

    recalls: list[float] = []
    for q_idx in range(found_arr.shape[0]):
        exact_set = {int(v) for v in exact_arr[q_idx, :valid_k] if int(v) >= 0}
        if not exact_set:
            continue
        found_set = {int(v) for v in found_arr[q_idx, :valid_k] if int(v) >= 0}
        recalls.append(float(len(found_set & exact_set)) / float(len(exact_set)))

    if not recalls:
        return float("nan")
    return float(np.mean(recalls))


def semantic_recall_at_k(
    found: np.ndarray,
    query_ids: np.ndarray,
    ground_truth: dict[int, list[int]],
    eligible_corpus_ids: np.ndarray | Iterable[int],
    k: int = 10,
) -> tuple[float, int]:
    """Compute subset-aware Semantic Recall@k and count queries without eligible positives.

    Why filtering `ground_truth[qid]` to `eligible_corpus_ids` is essential:
        In scaling experiments (10k / 100k / 500k subsets), a query's ground-truth
        duplicate question might not have been sampled into the smaller 10k subset.
        Penalizing the index for failing to retrieve an absent document would
        confound subset sampling coverage with retrieval accuracy. Therefore we
        intersect `ground_truth[qid]` with `eligible_corpus_ids` to form `G(q)`,
        exclude queries with `|G(q)| == 0` (returning that excluded count), and
        average `|A_k(q) ∩ G(q)| / |G(q)|` over evaluable queries.

    Returns:
        `(mean_semantic_recall, excluded_query_count)`. If all queries are excluded,
        `mean_semantic_recall` is `float("nan")`.
    """
    valid_k = validate_k(k)
    found_arr = np.asarray(found, dtype=np.int64)
    qids_arr = np.asarray(query_ids, dtype=np.int64)

    if found_arr.ndim != 2:
        raise ValueError(f"found must be a 2D array, got shape={found_arr.shape}.")
    if qids_arr.ndim != 1 or qids_arr.shape[0] != found_arr.shape[0]:
        raise ValueError(
            f"query_ids shape {qids_arr.shape} must align with found rows ({found_arr.shape[0]})."
        )
    if found_arr.shape[1] < valid_k:
        raise ValueError(
            f"found has {found_arr.shape[1]} columns, fewer than requested k={valid_k}."
        )

    if isinstance(eligible_corpus_ids, set):
        eligible_set = {int(x) for x in eligible_corpus_ids if int(x) >= 0}
    elif isinstance(eligible_corpus_ids, np.ndarray):
        eligible_set = set(
            int(x) for x in eligible_corpus_ids[eligible_corpus_ids >= 0].tolist()
        )
    else:
        eligible_set = {int(x) for x in eligible_corpus_ids if int(x) >= 0}

    recalls: list[float] = []
    excluded_count = 0

    for q_idx in range(found_arr.shape[0]):
        qid = int(qids_arr[q_idx])
        raw_positives = ground_truth.get(qid)
        if raw_positives is None and str(qid) in ground_truth:
            # Defensive fallback if a caller passed raw string-keyed JSON directly.
            raw_positives = ground_truth[str(qid)]  # type: ignore[index]

        if not raw_positives:
            excluded_count += 1
            continue

        eligible_positives = {int(pid) for pid in raw_positives if int(pid) in eligible_set}
        if not eligible_positives:
            excluded_count += 1
            continue

        retrieved_set = {int(v) for v in found_arr[q_idx, :valid_k] if int(v) >= 0}
        hit_ratio = float(len(retrieved_set & eligible_positives)) / float(
            len(eligible_positives)
        )
        recalls.append(hit_ratio)

    if not recalls:
        return float("nan"), excluded_count
    return float(np.mean(recalls)), excluded_count


def set_overlap_at_k(
    ids_a: np.ndarray,
    ids_b: np.ndarray,
    k: int = 10,
) -> float:
    """Symmetric/reference top-k set overlap between two retrieval outputs (for E2)."""
    return ann_recall_at_k(found=ids_a, exact=ids_b, k=k)


def rank_order_agreement_at_k(
    ids_a: np.ndarray,
    ids_b: np.ndarray,
    k: int = 10,
) -> dict[str, float]:
    """Compare exact rank-by-rank ID agreement between two `(Q, >=k)` ID matrices.

    Returns:
        `{"position_agreement": ..., "exact_list_agreement": ...}` where
        `position_agreement` is the fraction of `(query, rank)` slots matching
        identically and `exact_list_agreement` is the fraction of queries whose
        entire ordered top-k list matches position-for-position.
    """
    valid_k = validate_k(k)
    a = np.asarray(ids_a, dtype=np.int64)[:, :valid_k]
    b = np.asarray(ids_b, dtype=np.int64)[:, :valid_k]
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in rank agreement: {a.shape} vs {b.shape}.")
    eq = a == b
    return {
        "position_agreement": float(np.mean(eq)),
        "exact_list_agreement": float(np.mean(np.all(eq, axis=1))),
    }


def summarize_seed_values(values: Sequence[float]) -> dict[str, float]:
    """Aggregate multi-seed observations (e.g. seeds 42, 43, 44) as mean ± std (ddof=1).

    Why `ddof=1` (Bessel's correction):
        3 random seeds represent a small sample from the distribution of random
        initializations / hash draws. Dividing squared deviations by `n - 1`
        (`ddof=1`) yields the unbiased sample variance estimator instead of
        underestimating spread by 1/3 (`ddof=0`).
    """
    arr = np.asarray(list(values), dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    n = int(finite.size)
    if n == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0.0}
    mean_val = float(np.mean(finite))
    # A single seed carries no information about spread: report NaN, never a fake 0.
    std_val = float(np.std(finite, ddof=1)) if n >= 2 else float("nan")
    return {"mean": mean_val, "std": std_val, "n": float(n)}


def format_mean_std(values: Sequence[float], precision: int = 4) -> str:
    """Format multi-seed metric observations as `'mean ± std'` using `ddof=1`."""
    stats = summarize_seed_values(values)
    if stats["n"] == 0 or np.isnan(stats["mean"]):
        return "nan"
    if stats["n"] < 2:
        return f"{stats['mean']:.{precision}f} (n=1, std undefined)"
    return f"{stats['mean']:.{precision}f} ± {stats['std']:.{precision}f}"


def aggregate_seed_dataframe(
    df: pd.DataFrame,
    group_cols: Sequence[str],
    metric_cols: Sequence[str],
) -> pd.DataFrame:
    """Group a per-seed benchmark DataFrame and compute `mean` and `std` (`ddof=1`)."""
    records: list[dict[str, Any]] = []
    grouped = df.groupby(list(group_cols), dropna=False, sort=False)
    for keys, sub_df in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict[str, Any] = dict(zip(group_cols, keys))
        row["num_seeds"] = int(len(sub_df))
        for col in metric_cols:
            if col not in sub_df.columns:
                continue
            stats = summarize_seed_values(sub_df[col].to_numpy(dtype=np.float64))
            row[f"{col}_mean"] = stats["mean"]
            row[f"{col}_std"] = stats["std"]
        records.append(row)
    return pd.DataFrame(records)
