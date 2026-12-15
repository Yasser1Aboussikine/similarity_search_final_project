"""Experiment runners, Matplotlib plotters (E2, E5, E6, E7), and live-swap CLI.

Role in pipeline:
    Automates all four Member 2 experimental studies plus an interactive sub-second
    `live-swap` command for oral defense demonstrations:
      - `e2`: Distance metrics (cosine, dot, euclidean) on raw vs unit-normalized
              vectors using exact Flat search; quantifies set overlap, rank-order
              agreement, semantic recall, and latency.
      - `e5`: Scaling across nested corpus sizes (10k, 100k, 500k + optional 50k)
              comparing O(N*d) Flat vs logarithmic-like HNSW; computes 10x scaling
              ratios and renders scaling curves.
      - `e6`: Incompatible embedding spaces (Transformer corpus queried with
              matched Transformer queries vs mismatched GRU queries using
              `allow_incompatible_space=True`), demonstrating provenance enforcement
              and cross-space recall collapse.
      - `e7`: Approximate retrieval hyperparameter sweeps across encoders for
              LSH (`n_bits x n_tables`), IVF (`nprobe`), and HNSW (`ef_search`),
              plotting Recall@10 vs single-query latency Pareto curves with exact
              Flat reference points.
      - `live-swap`: Instant config-driven query demo (`--config` + `--override`)
              printing top-10 IDs, scores, optional text, and latency.
"""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any

import matplotlib

# Non-interactive Agg backend guarantees headless plot saving never blocks or
# requires an X11/GUI window loop on servers, CI, or PowerShell terminals.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from search.benchmark import (
    BENCHMARK_CSV_COLUMNS,
    benchmark_bundle,
    export_benchmark_csv,
)
from search.evaluation import (
    DEFAULT_SEEDS,
    aggregate_seed_dataframe,
    rank_order_agreement_at_k,
    semantic_recall_at_k,
    set_overlap_at_k,
)
from search.factory import (
    apply_config_overrides,
    build_index_from_config,
    config_for_seed,
    load_config,
    resolve_split,
    variant_name,
)
from search.flat import ExactResultCache
from search.hnsw import HNSWIndex
from search.ivf import IVFIndex
from search.loader import ArtifactBundle, load_artifacts


def _resolve_available_bundles(
    cfg: dict[str, Any],
    encoder: str,
    seeds: list[int],
    corpus_size: int | None,
    artifacts_dir: str | Path | None,
    split: str | None = None,
) -> list[ArtifactBundle]:
    """Load bundles across requested seeds, or a single direct `--artifacts-dir` bundle."""
    data_cfg = cfg.get("data", {})
    artifacts_root = Path(data_cfg.get("artifacts_root", "artifacts"))

    if artifacts_dir is not None and (Path(artifacts_dir) / "corpus_embeddings.npy").exists():
        return [
            load_artifacts(
                artifacts_dir=artifacts_dir,
                encoder=encoder,
                seed=int(cfg.get("seed", 42)),
                corpus_size=corpus_size,
                split=split,
            )
        ]

    root = Path(artifacts_dir) if artifacts_dir is not None else artifacts_root
    bundles: list[ArtifactBundle] = []
    for seed in seeds:
        seed_dir = root / "embeddings" / encoder / f"seed_{seed}"
        if seed_dir.exists():
            bundles.append(
                load_artifacts(
                    artifacts_root=root,
                    encoder=encoder,
                    seed=seed,
                    corpus_size=corpus_size,
                    split=split,
                )
            )
    if not bundles:
        # Fall back to configured single seed to surface a clear FileNotFoundError if missing.
        bundles.append(
            load_artifacts(
                artifacts_root=root,
                encoder=encoder,
                seed=seeds[0] if seeds else int(cfg.get("seed", 42)),
                corpus_size=corpus_size,
                split=split,
            )
        )
    return bundles


def _discover_encoders(
    cfg: dict[str, Any],
    requested_encoders: list[str] | None,
    artifacts_dir: str | Path | None,
) -> list[str]:
    """Discover available encoder folders under `artifacts/embeddings/` or mock bundle."""
    if requested_encoders:
        return requested_encoders
    if artifacts_dir is not None and (Path(artifacts_dir) / "corpus_embeddings.npy").exists():
        bundle = load_artifacts(artifacts_dir=artifacts_dir)
        return [bundle.encoder]

    root = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else Path(cfg.get("data", {}).get("artifacts_root", "artifacts"))
    )
    emb_dir = root / "embeddings"
    if emb_dir.exists():
        found = sorted(p.name for p in emb_dir.iterdir() if p.is_dir())
        if found:
            return found
    return [variant_name(cfg)]


# ---------------------------------------------------------------------------
# Experiment E2: Distance Metrics (Cosine vs Dot vs Euclidean, Raw vs Norm)
# ---------------------------------------------------------------------------


def run_experiment_e2(
    config_path: str | Path = "configs/default.yaml",
    artifacts_dir: str | Path | None = None,
    out_dir: str | Path = "results/e2",
    seeds: list[int] | None = None,
    split: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run E2 across `{cosine, dot, euclidean} x {raw, normalized}` with exact Flat."""
    cfg = load_config(config_path)
    query_split = resolve_split(cfg, split)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    encoder = variant_name(cfg)
    corpus_size = cfg.get("data", {}).get("corpus_size")
    seed_list = seeds if seeds is not None else list(DEFAULT_SEEDS)

    bundles = _resolve_available_bundles(
        cfg=cfg,
        encoder=encoder,
        seeds=seed_list,
        corpus_size=corpus_size,
        artifacts_dir=artifacts_dir,
        split=query_split,
    )

    bench_rows: list[dict[str, Any]] = []
    e2_rows: list[dict[str, Any]] = []
    cache = ExactResultCache()

    for bundle in bundles:
        # Reference ranking: unit-normalized Cosine exact Flat.
        ref_cfg = apply_config_overrides(
            cfg,
            {"search.index": "flat", "search.metric": "cosine", "search.normalize": True},
        )
        _, ref_ids, _ = benchmark_bundle(bundle=bundle, config=ref_cfg, exact_cache=cache)

        for normalize_flag in (False, True):
            mode_label = "normalized" if normalize_flag else "raw"
            for metric in ("cosine", "dot", "euclidean"):
                run_cfg = apply_config_overrides(
                    cfg,
                    {
                        "search.index": "flat",
                        "search.metric": metric,
                        "search.normalize": normalize_flag,
                    },
                )
                row, found_ids, _ = benchmark_bundle(
                    bundle=bundle, config=run_cfg, exact_cache=cache
                )
                bench_rows.append(row)

                top_k = min(10, found_ids.shape[1])
                overlap = set_overlap_at_k(found_ids, ref_ids, k=top_k)
                agreement = rank_order_agreement_at_k(found_ids, ref_ids, k=top_k)

                e2_rows.append(
                    {
                        "encoder": bundle.encoder,
                        "seed": bundle.seed,
                        "corpus_size": int(bundle.corpus_ids.shape[0]),
                        "vector_regime": mode_label,
                        "config_normalize": normalize_flag,
                        "effective_normalized": row["normalized"],
                        "metric": metric,
                        "top10_set_overlap_vs_unit_cosine": overlap,
                        "position_rank_agreement": agreement["position_agreement"],
                        "exact_list_agreement": agreement["exact_list_agreement"],
                        "semantic_recall_at_10": row["semantic_recall_at_10"],
                        "mean_ms": row["mean_ms"],
                        "p95_ms": row["p95_ms"],
                    }
                )

    bench_df = export_benchmark_csv(bench_rows, out_path / "e2_benchmark.csv")
    e2_df = pd.DataFrame(e2_rows)
    e2_df.to_csv(out_path / "e2_metric_comparison.csv", index=False)

    summary_df = aggregate_seed_dataframe(
        e2_df,
        group_cols=["vector_regime", "metric"],
        metric_cols=[
            "top10_set_overlap_vs_unit_cosine",
            "position_rank_agreement",
            "exact_list_agreement",
            "semantic_recall_at_10",
            "mean_ms",
        ],
    )
    summary_df.to_csv(out_path / "e2_summary_mean_std.csv", index=False)
    _plot_e2(summary_df, out_path / "e2_metrics_comparison.png")
    return bench_df, summary_df


def _plot_e2(summary_df: pd.DataFrame, plot_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = [
        f"{r['metric']}\n({r['vector_regime']})" for _, r in summary_df.iterrows()
    ]
    x = np.arange(len(labels))

    axes[0].bar(
        x - 0.18,
        summary_df["top10_set_overlap_vs_unit_cosine_mean"],
        width=0.35,
        label="Top-10 Set Overlap",
        color="#2563eb",
    )
    axes[0].bar(
        x + 0.18,
        summary_df["position_rank_agreement_mean"],
        width=0.35,
        label="Exact Rank Agreement",
        color="#10b981",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0.0, 1.08)
    axes[0].set_ylabel("Agreement with Unit Cosine")
    axes[0].set_title("E2: Ranking Equivalence & Divergence")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    sem_vals = summary_df["semantic_recall_at_10_mean"].fillna(0.0)
    axes[1].bar(
        x,
        sem_vals,
        yerr=summary_df["semantic_recall_at_10_std"].fillna(0.0),
        capsize=4,
        color="#7c3aed",
        width=0.5,
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.5)
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_ylabel("Semantic Recall@10")
    axes[1].set_title("E2: Semantic Recall@10 Across Metrics")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experiment E5: Corpus Scaling (10k -> 50k -> 100k -> 500k, Flat vs HNSW)
# ---------------------------------------------------------------------------


def run_experiment_e5(
    config_path: str | Path = "configs/default.yaml",
    artifacts_dir: str | Path | None = None,
    out_dir: str | Path = "results/e5",
    sizes: list[int] | None = None,
    include_50k: bool = False,
    seeds: list[int] | None = None,
    split: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run E5 scaling comparison (`flat` vs `hnsw`) across nested corpus subsets."""
    cfg = load_config(config_path)
    query_split = resolve_split(cfg, split)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    encoder = variant_name(cfg)
    seed_list = seeds if seeds is not None else list(DEFAULT_SEEDS)

    if sizes is not None:
        target_sizes = sorted(int(s) for s in sizes)
    else:
        target_sizes = [10_000, 50_000, 100_000, 500_000] if include_50k else [10_000, 100_000, 500_000]

    # Probe maximum available corpus rows so mock smoke runs (e.g. 10k max) auto-adapt
    # if default [10k, 100k, 500k] exceeds the mock corpus size.
    full_bundles = _resolve_available_bundles(
        cfg=cfg,
        encoder=encoder,
        seeds=seed_list,
        corpus_size=None,
        artifacts_dir=artifacts_dir,
        split=query_split,
    )
    max_available = min(int(b.corpus_ids.shape[0]) for b in full_bundles)
    feasible_sizes = [s for s in target_sizes if s <= max_available]
    if not feasible_sizes:
        feasible_sizes = [max_available]

    bench_rows: list[dict[str, Any]] = []
    cache = ExactResultCache()

    for size in feasible_sizes:
        sized_bundles = _resolve_available_bundles(
            cfg=cfg,
            encoder=encoder,
            seeds=seed_list,
            corpus_size=size,
            artifacts_dir=artifacts_dir,
            split=query_split,
        )
        for bundle in sized_bundles:
            for idx_type in ("flat", "hnsw"):
                run_cfg = apply_config_overrides(cfg, {"search.index": idx_type})
                row, _, _ = benchmark_bundle(
                    bundle=bundle, config=run_cfg, exact_cache=cache
                )
                bench_rows.append(row)

    bench_df = export_benchmark_csv(bench_rows, out_path / "e5_scaling_benchmark.csv")
    agg_df = aggregate_seed_dataframe(
        bench_df,
        group_cols=["index", "corpus_size"],
        metric_cols=[
            "mean_ms",
            "p95_ms",
            "build_seconds",
            "index_bytes",
            "peak_rss_bytes",
            "ann_recall_at_10",
            "semantic_recall_at_10",
        ],
    )
    agg_df.to_csv(out_path / "e5_scaling_summary.csv", index=False)

    ratios_df = _compute_scaling_ratios(agg_df)
    ratios_df.to_csv(out_path / "e5_scaling_ratios.csv", index=False)

    _plot_e5(agg_df, out_path / "e5_scaling.png")
    return bench_df, ratios_df


def _compute_scaling_ratios(agg_df: pd.DataFrame) -> pd.DataFrame:
    """Compute step-to-step (including 10x 10k->100k) scaling factors per index."""
    ratio_rows: list[dict[str, Any]] = []
    for idx_name, sub in agg_df.groupby("index"):
        ordered = sub.sort_values("corpus_size").reset_index(drop=True)
        for i in range(1, len(ordered)):
            prev_row = ordered.iloc[i - 1]
            curr_row = ordered.iloc[i]
            size_factor = float(curr_row["corpus_size"]) / max(float(prev_row["corpus_size"]), 1.0)
            ratio_rows.append(
                {
                    "index": idx_name,
                    "from_size": int(prev_row["corpus_size"]),
                    "to_size": int(curr_row["corpus_size"]),
                    "corpus_growth_factor": size_factor,
                    "mean_ms_ratio": float(curr_row["mean_ms_mean"]) / max(float(prev_row["mean_ms_mean"]), 1e-9),
                    "build_seconds_ratio": float(curr_row["build_seconds_mean"]) / max(float(prev_row["build_seconds_mean"]), 1e-9),
                    "index_bytes_ratio": float(curr_row["index_bytes_mean"]) / max(float(prev_row["index_bytes_mean"]), 1.0),
                    "peak_rss_ratio": float(curr_row["peak_rss_bytes_mean"]) / max(float(prev_row["peak_rss_bytes_mean"]), 1.0),
                }
            )
    return pd.DataFrame(ratio_rows)


def _plot_e5(agg_df: pd.DataFrame, plot_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    palette = {"flat": "#dc2626", "hnsw": "#2563eb"}

    for idx_name, sub in agg_df.groupby("index"):
        ordered = sub.sort_values("corpus_size")
        sizes = ordered["corpus_size"].to_numpy()
        color = palette.get(str(idx_name), "#111827")

        axes[0].plot(sizes, ordered["mean_ms_mean"], marker="o", label=str(idx_name).upper(), color=color)
        axes[1].plot(sizes, ordered["build_seconds_mean"], marker="o", label=str(idx_name).upper(), color=color)
        axes[2].plot(
            sizes,
            ordered["index_bytes_mean"] / (1024.0 * 1024.0),
            marker="o",
            label=str(idx_name).upper(),
            color=color,
        )

    axes[0].axhline(50.0, linestyle="--", color="#6b7280", linewidth=1.0, label="50 ms SLA")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Corpus Size (N)")
    axes[0].set_ylabel("Mean Query Latency (ms)")
    axes[0].set_title("E5: Single-Query Latency Scaling")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, which="both", alpha=0.3)

    axes[1].set_xscale("log")
    axes[1].set_xlabel("Corpus Size (N)")
    axes[1].set_ylabel("Build Time (seconds)")
    axes[1].set_title("E5: Index Build Time")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, which="both", alpha=0.3)

    axes[2].set_xscale("log")
    axes[2].set_xlabel("Corpus Size (N)")
    axes[2].set_ylabel("Index Footprint (MiB)")
    axes[2].set_title("E5: Serialized Index Memory")
    axes[2].legend(fontsize=8)
    axes[2].grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experiment E6: Incompatible Embedding Spaces (Transformer Corpus vs GRU Q)
# ---------------------------------------------------------------------------


def run_experiment_e6(
    config_path: str | Path = "configs/default.yaml",
    corpus_encoder: str = "transformer",
    incompatible_query_encoder: str = "gru",
    artifacts_dir: str | Path | None = None,
    incompatible_query_dir: str | Path | None = None,
    out_dir: str | Path = "results/e6",
    seeds: list[int] | None = None,
    split: str | None = None,
) -> pd.DataFrame:
    """Run E6 comparing matched vs cross-encoder queries on the same corpus index.

    Runs on exact Flat (so the collapse cannot be blamed on approximation) and on
    the configured index. Diagnostics per condition: mean top-1 score, share of
    distinct IDs among all returned slots, and the share of result lists that
    contain the single most-returned corpus item (hub detection).
    """
    cfg = load_config(config_path)
    query_split = resolve_split(cfg, split)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    data_cfg = cfg.get("data", {})
    artifacts_root = data_cfg.get("artifacts_root", "artifacts")
    corpus_size = data_cfg.get("corpus_size")
    seed_list = seeds if seeds is not None else list(DEFAULT_SEEDS)

    top_k = int(cfg.get("search", {}).get("top_k", 10))
    eval_k = min(10, top_k)

    # Determine active seeds (single bundle if direct override paths are given).
    if artifacts_dir is not None and (Path(artifacts_dir) / "corpus_embeddings.npy").exists():
        active_seeds = [int(cfg.get("seed", 42))]
    else:
        root_check = Path(artifacts_dir) if artifacts_dir is not None else Path(artifacts_root)
        active_seeds = [
            s
            for s in seed_list
            if (root_check / "embeddings" / corpus_encoder / f"seed_{s}").exists()
        ] or [seed_list[0]]

    records: list[dict[str, Any]] = []

    for seed in active_seeds:
        matched_bundle = load_artifacts(
            artifacts_root=artifacts_root,
            encoder=corpus_encoder,
            seed=seed,
            corpus_size=corpus_size,
            artifacts_dir=artifacts_dir,
            allow_incompatible_space=False,
            split=query_split,
        )

        # Verify provenance guard rejects cross-encoder loading when flag is False.
        guard_blocked = False
        try:
            _ = load_artifacts(
                artifacts_root=artifacts_root,
                encoder=corpus_encoder,
                seed=seed,
                corpus_size=corpus_size,
                artifacts_dir=artifacts_dir,
                query_encoder=incompatible_query_encoder,
                query_artifacts_dir=incompatible_query_dir,
                allow_incompatible_space=False,
                split=query_split,
            )
        except ValueError:
            guard_blocked = True

        mismatched_bundle = load_artifacts(
            artifacts_root=artifacts_root,
            encoder=corpus_encoder,
            seed=seed,
            corpus_size=corpus_size,
            artifacts_dir=artifacts_dir,
            query_encoder=incompatible_query_encoder,
            query_artifacts_dir=incompatible_query_dir,
            allow_incompatible_space=True,
            split=query_split,
        )
        if not np.array_equal(matched_bundle.query_ids, mismatched_bundle.query_ids):
            raise ValueError("Matched and incompatible query sets differ; E6 needs the same queries.")

        configured = str(cfg.get("search", {}).get("index", "hnsw")).strip().lower()
        index_names = ["flat"] + ([configured] if configured != "flat" else [])
        for index_name in index_names:
            run_cfg = config_for_seed(apply_config_overrides(cfg, {"search.index": index_name}), seed)
            index = build_index_from_config(run_cfg)
            index.build(matched_bundle.corpus_embeddings, matched_bundle.corpus_ids)
            records.extend(
                _e6_conditions(index, index_name, matched_bundle, mismatched_bundle, top_k, eval_k, seed, guard_blocked)
            )

    df = pd.DataFrame(records)
    df.to_csv(out_path / "e6_incompatible_spaces.csv", index=False)

    summary_df = aggregate_seed_dataframe(
        df,
        group_cols=["index", "condition", "corpus_encoder", "query_encoder"],
        metric_cols=["semantic_recall_at_10", "mean_top1_score", "distinct_result_share", "top_item_list_share"],
    )
    summary_df.to_csv(out_path / "e6_summary_mean_std.csv", index=False)
    _plot_e6(summary_df, out_path / "e6_incompatible_spaces.png")
    return df


def _e6_conditions(
    index: Any,
    index_name: str,
    matched_bundle: ArtifactBundle,
    mismatched_bundle: ArtifactBundle,
    top_k: int,
    eval_k: int,
    seed: int,
    guard_blocked: bool,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for label, q_bundle in (
        (f"{matched_bundle.encoder} -> {matched_bundle.query_encoder} (matched)", matched_bundle),
        (f"{mismatched_bundle.encoder} -> {mismatched_bundle.query_encoder} (incompatible)", mismatched_bundle),
    ):
        exclude = (
            q_bundle.query_ids
            if np.any(np.isin(q_bundle.query_ids, matched_bundle.corpus_ids))
            else None
        )
        found_ids, found_scores = index.search(
            q_bundle.query_embeddings, k=top_k, exclude_ids=exclude
        )
        valid = found_ids[:, :eval_k][found_ids[:, :eval_k] >= 0]
        counts = pd.Series(valid).value_counts()
        gt = matched_bundle.ground_truth or q_bundle.ground_truth
        if gt is not None:
            sem_rec, excluded = semantic_recall_at_k(
                found=found_ids[:, :eval_k],
                query_ids=q_bundle.query_ids,
                ground_truth=gt,
                eligible_corpus_ids=matched_bundle.corpus_ids,
                k=eval_k,
            )
        else:
            sem_rec, excluded = float("nan"), int(q_bundle.query_ids.shape[0])

        records.append(
            {
                "seed": seed,
                "corpus_encoder": matched_bundle.encoder,
                "query_encoder": q_bundle.query_encoder,
                "condition": label,
                "corpus_size": int(matched_bundle.corpus_ids.shape[0]),
                "query_split": q_bundle.query_split or "all",
                "index": index_name,
                "provenance_guard_rejected_without_flag": guard_blocked,
                "semantic_recall_at_10": sem_rec,
                "excluded_queries": excluded,
                "mean_top1_score": float(np.nanmean(found_scores[:, 0])),
                "distinct_result_share": float(counts.size) / float(max(valid.size, 1)),
                "top_item_list_share": float(counts.iloc[0]) / float(found_ids.shape[0]) if counts.size else float("nan"),
            }
        )
    return records


def _plot_e6(summary_df: pd.DataFrame, plot_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(max(6.8, 2.6 * len(summary_df)), 4.4))
    labels = [
        f"{str(r['index']).upper()}\n{r['condition']}" if "index" in summary_df.columns else str(r["condition"])
        for _, r in summary_df.iterrows()
    ]
    x = np.arange(len(labels))
    vals = summary_df["semantic_recall_at_10_mean"].fillna(0.0).to_numpy()
    errs = summary_df["semantic_recall_at_10_std"].fillna(0.0).to_numpy()
    colors = ["#16a34a" if "matched" in lbl else "#dc2626" for lbl in labels]

    ax.bar(x, vals, yerr=errs, capsize=5, color=colors, width=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Semantic Recall@10")
    ax.set_title("E6: Matched vs Incompatible Query Embedding Space")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Experiment E7: Approximate Retrieval Hyperparameter Sweeps
# ---------------------------------------------------------------------------

LSH_N_BITS_SWEEP: tuple[int, ...] = (8, 12, 16)
LSH_N_TABLES_SWEEP: tuple[int, ...] = (4, 8, 16)
IVF_NPROBE_SWEEP: tuple[int, ...] = (1, 4, 8, 16, 32, 64)
HNSW_EF_SEARCH_SWEEP: tuple[int, ...] = (16, 32, 64, 128, 256)
# Optional structural sweeps (`--structural`): parameters that require a rebuild.
IVF_NLIST_SWEEP: tuple[int, ...] = (128, 256, 512, 1024, 2048)
HNSW_M_SWEEP: tuple[int, ...] = (8, 16, 32, 64)


def run_experiment_e7(
    config_path: str | Path = "configs/default.yaml",
    artifacts_dir: str | Path | None = None,
    encoders: list[str] | None = None,
    out_dir: str | Path = "results/e7",
    seeds: list[int] | None = None,
    split: str | None = None,
    structural: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sweep LSH, IVF, and HNSW across encoders against exact Flat reference.

    Query-time knobs (`nprobe`, `ef_search`) reuse one built index per run. With
    `structural=True`, also rebuilds IVF across `nlist` (at the configured
    `nprobe`) and HNSW across `M` (at the configured `ef_search`).
    """
    cfg = load_config(config_path)
    query_split = resolve_split(cfg, split)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    corpus_size = cfg.get("data", {}).get("corpus_size")
    seed_list = seeds if seeds is not None else list(DEFAULT_SEEDS)
    encoder_list = _discover_encoders(cfg, encoders, artifacts_dir)

    all_rows: list[dict[str, Any]] = []
    cache = ExactResultCache()

    for encoder in encoder_list:
        bundles = _resolve_available_bundles(
            cfg=cfg,
            encoder=encoder,
            seeds=seed_list,
            corpus_size=corpus_size,
            artifacts_dir=artifacts_dir,
            split=query_split,
        )
        for bundle in bundles:
            seed_cfg = config_for_seed(cfg, bundle.seed)
            # 1. Exact Flat baseline point.
            flat_cfg = apply_config_overrides(cfg, {"search.index": "flat"})
            flat_row, _, _ = benchmark_bundle(
                bundle=bundle, config=flat_cfg, exact_cache=cache
            )
            all_rows.append(flat_row)

            # 2. LSH grid: n_bits in {8, 12, 16} x n_tables in {4, 8, 16}.
            for n_bits in LSH_N_BITS_SWEEP:
                for n_tables in LSH_N_TABLES_SWEEP:
                    lsh_cfg = apply_config_overrides(
                        cfg,
                        {
                            "search.index": "lsh",
                            "search.lsh.n_bits": n_bits,
                            "search.lsh.n_tables": n_tables,
                            "search.lsh.fallback": "none",
                        },
                    )
                    lsh_row, _, _ = benchmark_bundle(
                        bundle=bundle, config=lsh_cfg, exact_cache=cache
                    )
                    all_rows.append(lsh_row)

            # 3. IVF sweep: build coarse clustering ONCE per (encoder, seed), then
            # dynamically probe nprobe in {1, 4, 8, 16, 32, 64}.
            ivf_base_cfg = apply_config_overrides(
                seed_cfg, {"search.index": "ivf", "search.ivf.nprobe": IVF_NPROBE_SWEEP[0]}
            )
            ivf_index = build_index_from_config(ivf_base_cfg)
            assert isinstance(ivf_index, IVFIndex)
            t0_ivf = time.perf_counter_ns()
            ivf_index.build(bundle.corpus_embeddings, bundle.corpus_ids)
            ivf_build_sec = float(time.perf_counter_ns() - t0_ivf) / 1_000_000_000.0

            for nprobe in IVF_NPROBE_SWEEP:
                ivf_index.set_nprobe(nprobe)
                ivf_cfg = apply_config_overrides(
                    cfg, {"search.index": "ivf", "search.ivf.nprobe": nprobe}
                )
                ivf_row, _, _ = benchmark_bundle(
                    bundle=bundle,
                    config=ivf_cfg,
                    prebuilt_index=ivf_index,
                    premeasured_build_seconds=ivf_build_sec,
                    exact_cache=cache,
                )
                all_rows.append(ivf_row)

            # 4. HNSW sweep: build graph ONCE per (encoder, seed), then dynamically
            # vary ef_search in {16, 32, 64, 128, 256}.
            hnsw_base_cfg = apply_config_overrides(
                seed_cfg,
                {"search.index": "hnsw", "search.hnsw.ef_search": HNSW_EF_SEARCH_SWEEP[0]},
            )
            hnsw_index = build_index_from_config(hnsw_base_cfg)
            assert isinstance(hnsw_index, HNSWIndex)
            t0_hnsw = time.perf_counter_ns()
            hnsw_index.build(bundle.corpus_embeddings, bundle.corpus_ids)
            hnsw_build_sec = float(time.perf_counter_ns() - t0_hnsw) / 1_000_000_000.0

            for ef_search in HNSW_EF_SEARCH_SWEEP:
                hnsw_index.set_ef_search(ef_search)
                hnsw_cfg = apply_config_overrides(
                    cfg, {"search.index": "hnsw", "search.hnsw.ef_search": ef_search}
                )
                hnsw_row, _, _ = benchmark_bundle(
                    bundle=bundle,
                    config=hnsw_cfg,
                    prebuilt_index=hnsw_index,
                    premeasured_build_seconds=hnsw_build_sec,
                    exact_cache=cache,
                )
                all_rows.append(hnsw_row)

            # 5. Optional structural sweeps (each setting is a separate build).
            if structural:
                for nlist in IVF_NLIST_SWEEP:
                    if nlist > bundle.corpus_ids.shape[0]:
                        continue
                    nlist_cfg = apply_config_overrides(cfg, {"search.index": "ivf", "search.ivf.nlist": nlist})
                    row, _, _ = benchmark_bundle(bundle=bundle, config=nlist_cfg, exact_cache=cache)
                    all_rows.append(row)
                for m_links in HNSW_M_SWEEP:
                    m_cfg = apply_config_overrides(cfg, {"search.index": "hnsw", "search.hnsw.M": m_links})
                    row, _, _ = benchmark_bundle(bundle=bundle, config=m_cfg, exact_cache=cache)
                    all_rows.append(row)

    bench_df = export_benchmark_csv(all_rows, out_path / "e7_sweep_benchmark.csv")
    summary_df = aggregate_seed_dataframe(
        bench_df,
        group_cols=["encoder", "index", "index_params"],
        metric_cols=[
            "ann_recall_at_10",
            "semantic_recall_at_10",
            "mean_ms",
            "p95_ms",
            "build_seconds",
            "index_bytes",
            "short_result_rate",
            "lsh_avg_candidates",
        ],
    )
    summary_df.to_csv(out_path / "e7_sweep_summary.csv", index=False)

    _plot_e7_pareto(
        summary_df,
        recall_col="ann_recall_at_10_mean",
        ylabel="ANN Recall@10 (vs Exact Flat)",
        title="E7: ANN Recall@10 vs Single-Query Latency",
        plot_path=out_path / "e7_ann_recall_vs_latency.png",
    )
    if summary_df["semantic_recall_at_10_mean"].notna().any():
        _plot_e7_pareto(
            summary_df,
            recall_col="semantic_recall_at_10_mean",
            ylabel="Semantic Recall@10 (Ground Truth)",
            title="E7: Semantic Recall@10 vs Single-Query Latency",
            plot_path=out_path / "e7_semantic_recall_vs_latency.png",
        )
    return bench_df, summary_df


def _plot_e7_pareto(
    summary_df: pd.DataFrame,
    recall_col: str,
    ylabel: str,
    title: str,
    plot_path: Path,
) -> None:
    """Plot Recall@10 vs Latency with one curve per `encoder x index` + Flat reference."""
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    markers = {"lsh": "s", "ivf": "^", "hnsw": "o", "flat": "*"}
    linestyles = {"lsh": ":", "ivf": "--", "hnsw": "-"}

    for (enc, idx_name), sub in summary_df.groupby(["encoder", "index"], sort=False):
        ordered = sub.sort_values("mean_ms_mean")
        x_ms = ordered["mean_ms_mean"].to_numpy()
        y_rec = ordered[recall_col].to_numpy()
        label = f"{enc} | {str(idx_name).upper()}"

        if str(idx_name) == "flat":
            ax.scatter(
                x_ms,
                y_rec,
                marker=markers["flat"],
                s=170,
                zorder=5,
                label=f"{label} (Exact Ref)",
            )
        else:
            ax.plot(
                x_ms,
                y_rec,
                marker=markers.get(str(idx_name), "o"),
                linestyle=linestyles.get(str(idx_name), "-"),
                linewidth=1.6,
                markersize=5.5,
                label=label,
            )

    ax.axvline(50.0, linestyle="--", color="#9ca3af", linewidth=1.0, label="50 ms SLA")
    ax.set_xscale("log")
    ax.set_xlabel("Mean Single-Query Latency (ms, log scale)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0.0, 1.05)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Live-Swap CLI Demo for Oral Exam Defense
# ---------------------------------------------------------------------------


def run_live_swap(
    config_path: str | Path = "configs/default.yaml",
    overrides: list[str] | None = None,
    artifacts_dir: str | Path | None = None,
    query_row: int = 0,
    split: str | None = None,
) -> dict[str, Any]:
    """Load precomputed embeddings, build configured index, and display 1-query top-10.

    `query_row` indexes the queries of the selected split (default `test`). To type
    a new question and include encoding time, use `python -m src.cli query`.
    """
    cfg = load_config(config_path, overrides=overrides)
    data_cfg = cfg.get("data", {})
    search_cfg = cfg.get("search", {})

    bundle = load_artifacts(
        artifacts_root=data_cfg.get("artifacts_root", "artifacts"),
        encoder=variant_name(cfg),
        seed=int(cfg.get("seed", 42)),
        corpus_size=data_cfg.get("corpus_size"),
        artifacts_dir=artifacts_dir,
        load_text_csvs=True,
        split=resolve_split(cfg, split),
    )

    if query_row < 0 or query_row >= bundle.query_embeddings.shape[0]:
        raise ValueError(
            f"query_row={query_row} out of range for {bundle.query_embeddings.shape[0]} queries."
        )

    index = build_index_from_config(config_for_seed(cfg, bundle.seed))
    t0_build = time.perf_counter_ns()
    index.build(bundle.corpus_embeddings, bundle.corpus_ids)
    build_sec = float(time.perf_counter_ns() - t0_build) / 1_000_000_000.0

    top_k = int(search_cfg.get("top_k", 10))
    single_q = np.ascontiguousarray(
        bundle.query_embeddings[query_row : query_row + 1], dtype=np.float32
    )
    qid = int(bundle.query_ids[query_row])
    exclude = (
        np.array([qid], dtype=np.int64)
        if np.any(bundle.corpus_ids == qid)
        else None
    )

    # Single warmup call to initialize FAISS OpenMP state, then timed live query.
    _ = index.search(single_q, k=top_k, exclude_ids=exclude)

    t0_q = time.perf_counter_ns()
    ids_out, scores_out = index.search(single_q, k=top_k, exclude_ids=exclude)
    query_ns = time.perf_counter_ns() - t0_q
    query_ms = float(query_ns) / 1_000_000.0
    query_sec = float(query_ns) / 1_000_000_000.0

    text_map: dict[int, str] = {}
    if bundle.corpus_df is not None:
        text_map = dict(
            zip(
                bundle.corpus_df["qid"].astype(int).tolist(),
                bundle.corpus_df["text"].astype(str).tolist(),
            )
        )
    query_text = None
    if bundle.queries_df is not None:
        matches = bundle.queries_df.loc[bundle.queries_df["qid"] == qid, "text"]
        if not matches.empty:
            query_text = str(matches.iloc[0])

    gt_set = set(bundle.ground_truth.get(qid, [])) if bundle.ground_truth else set()

    print("=" * 72)
    print(
        f"LIVE SWAP DEMO | index={search_cfg.get('index')} | "
        f"metric={search_cfg.get('metric')} | normalize={search_cfg.get('normalize')}"
    )
    print(
        f"Corpus: N={bundle.corpus_embeddings.shape[0]}, d={bundle.corpus_embeddings.shape[1]} "
        f"(encoder={bundle.encoder}, seed={bundle.seed})"
    )
    print(
        f"Build time: {build_sec:.4f} s | "
        f"Query latency: {query_ms:.3f} ms ({query_sec:.6f} s)"
    )
    print(f"Query [{query_row}] qid={qid}" + (f" | {query_text!r}" if query_text else ""))
    print("-" * 72)
    for rank, (cid, sc) in enumerate(zip(ids_out[0], scores_out[0]), start=1):
        cid_int = int(cid)
        hit_tag = " [GT HIT]" if cid_int in gt_set else ""
        snippet = f" | {text_map[cid_int][:55]}" if cid_int in text_map else ""
        print(f"  #{rank:02d}  id={cid_int:<10d}  score={float(sc): .6f}{hit_tag}{snippet}")
    print("=" * 72)

    return {
        "query_id": qid,
        "top_ids": ids_out[0],
        "top_scores": scores_out[0],
        "build_seconds": build_sec,
        "query_ms": query_ms,
        "query_seconds": query_sec,
    }


# ---------------------------------------------------------------------------
# Unified CLI Dispatcher
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Member 2 Similarity Search experiment runners & live-swap CLI."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # E2
    p_e2 = sub.add_parser("e2", help="Experiment E2: Cosine vs Dot vs L2 (raw & normalized).")
    p_e2.add_argument("--config", default="configs/default.yaml")
    p_e2.add_argument("--split", default=None, help="test (default), validation/val, or all")
    p_e2.add_argument("--artifacts-dir", default=None)
    p_e2.add_argument("--out-dir", default="results/e2")
    p_e2.add_argument("--seeds", type=int, nargs="+", default=None)

    # E5
    p_e5 = sub.add_parser("e5", help="Experiment E5: Corpus scaling (Flat vs HNSW).")
    p_e5.add_argument("--config", default="configs/default.yaml")
    p_e5.add_argument("--split", default=None, help="test (default), validation/val, or all")
    p_e5.add_argument("--artifacts-dir", default=None)
    p_e5.add_argument("--out-dir", default="results/e5")
    p_e5.add_argument("--sizes", type=int, nargs="+", default=None)
    p_e5.add_argument("--include-50k", action="store_true")
    p_e5.add_argument("--seeds", type=int, nargs="+", default=None)

    # E6
    p_e6 = sub.add_parser("e6", help="Experiment E6: Incompatible embedding spaces.")
    p_e6.add_argument("--config", default="configs/default.yaml")
    p_e6.add_argument("--split", default=None, help="test (default), validation/val, or all")
    p_e6.add_argument("--corpus-encoder", default="transformer")
    p_e6.add_argument("--query-encoder", default="gru")
    p_e6.add_argument("--artifacts-dir", default=None)
    p_e6.add_argument("--incompatible-query-dir", default=None)
    p_e6.add_argument("--out-dir", default="results/e6")
    p_e6.add_argument("--seeds", type=int, nargs="+", default=None)

    # E7
    p_e7 = sub.add_parser("e7", help="Experiment E7: LSH, IVF, HNSW approximate sweeps.")
    p_e7.add_argument("--config", default="configs/default.yaml")
    p_e7.add_argument("--split", default=None, help="test (default), validation/val, or all")
    p_e7.add_argument("--artifacts-dir", default=None)
    p_e7.add_argument("--encoders", nargs="+", default=None)
    p_e7.add_argument("--out-dir", default="results/e7")
    p_e7.add_argument("--seeds", type=int, nargs="+", default=None)
    p_e7.add_argument("--structural", action="store_true", help="Also sweep IVF nlist and HNSW M (rebuilds).")

    # live-swap
    p_ls = sub.add_parser("live-swap", help="Fast live configuration swap demo for oral exam.")
    p_ls.add_argument("--config", default="configs/default.yaml")
    p_ls.add_argument("--split", default=None, help="test (default), validation/val, or all")
    p_ls.add_argument("--artifacts-dir", default=None)
    p_ls.add_argument(
        "--override",
        action="append",
        default=[],
        help="Dotted YAML override, e.g. --override search.index=ivf",
    )
    p_ls.add_argument("--query-row", type=int, default=0)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "e2":
        _, summary = run_experiment_e2(
            config_path=args.config,
            artifacts_dir=args.artifacts_dir,
            out_dir=args.out_dir,
            seeds=args.seeds,
            split=args.split,
        )
        print(summary.to_string(index=False))
    elif args.command == "e5":
        _, ratios = run_experiment_e5(
            config_path=args.config,
            artifacts_dir=args.artifacts_dir,
            out_dir=args.out_dir,
            sizes=args.sizes,
            include_50k=args.include_50k,
            seeds=args.seeds,
            split=args.split,
        )
        print(ratios.to_string(index=False))
    elif args.command == "e6":
        df = run_experiment_e6(
            config_path=args.config,
            corpus_encoder=args.corpus_encoder,
            incompatible_query_encoder=args.query_encoder,
            artifacts_dir=args.artifacts_dir,
            incompatible_query_dir=args.incompatible_query_dir,
            out_dir=args.out_dir,
            seeds=args.seeds,
            split=args.split,
        )
        print(df.to_string(index=False))
    elif args.command == "e7":
        _, summary = run_experiment_e7(
            config_path=args.config,
            artifacts_dir=args.artifacts_dir,
            encoders=args.encoders,
            out_dir=args.out_dir,
            seeds=args.seeds,
            split=args.split,
            structural=args.structural,
        )
        print(summary.head(20).to_string(index=False))
    elif args.command == "live-swap":
        run_live_swap(
            config_path=args.config,
            overrides=args.override,
            artifacts_dir=args.artifacts_dir,
            query_row=args.query_row,
            split=args.split,
        )


if __name__ == "__main__":
    main()
