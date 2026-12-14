"""Single-query latency, build-time, memory footprint, and CSV benchmark harness.

Role in pipeline:
    Measures end-to-end online retrieval latency (`batch_size=1` after warmup,
    repeated across `repetitions` passes), index build duration, serialized/in-RAM
    index byte size, process peak RSS via `psutil`, ANN Recall@10, Semantic
    Recall@10, and short-result rates, exporting standardized 19-column CSV rows.

Why `time.perf_counter_ns()` is mandatory for latency benchmarking:
    1. Monotonicity: Backed by hardware performance counters (`QueryPerformanceCounter`
       on Windows, `CLOCK_MONOTONIC_RAW` on Linux), so NTP clock adjustments never
       skew or invert elapsed intervals.
    2. Nanosecond integer precision: Sub-millisecond ANN queries (e.g. HNSW ~0.1-0.4 ms)
       lose precision under coarse millisecond timers or float64 epoch subtraction.
    3. Wall-clock fidelity: Captures true CPU execution + memory-bus latency seen
       by a live user request (wrapping query normalization + search + ID mapping).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from search.base import SearchIndex
from search.evaluation import ann_recall_at_k, semantic_recall_at_k
from search.factory import (
    build_index_from_config,
    estimate_index_bytes,
    format_index_params,
    load_config,
)
from search.flat import DEFAULT_EXACT_CACHE, ExactResultCache
from search.loader import ArtifactBundle, load_artifacts

BENCHMARK_CSV_COLUMNS: list[str] = [
    "source",
    "encoder",
    "seed",
    "corpus_size",
    "metric",
    "normalized",
    "index",
    "index_params",
    "query_count",
    "semantic_recall_at_10",
    "ann_recall_at_10",
    "mean_ms",
    "p50_ms",
    "p95_ms",
    "p99_ms",
    "build_seconds",
    "index_bytes",
    "peak_rss_bytes",
    "short_result_rate",
]


def get_process_rss_bytes() -> int:
    """Return current resident set size (RSS) in bytes via `psutil`."""
    return int(psutil.Process(os.getpid()).memory_info().rss)


def measure_query_latency(
    index: SearchIndex,
    query_embeddings: np.ndarray,
    top_k: int = 10,
    exclude_ids: np.ndarray | None = None,
    batch_size: int = 1,
    warmup_queries: int = 100,
    repetitions: int = 3,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Run warmup queries, time `repetitions` passes with `perf_counter_ns`, and collect outputs.

    Each timed `index.search(...)` invocation wraps:
        query L2 normalization / preprocessing -> ANN/exact search -> int64 ID mapping
        & tie-breaking/padding.

    Returns:
        `(found_ids, found_scores, stats)` where `found_ids` / `found_scores` have
        shape `(Q, top_k)` and `stats` contains `mean_ms`, `p50_ms`, `p95_ms`,
        `p99_ms`, and `short_result_rate`.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if warmup_queries < 0:
        raise ValueError(f"warmup_queries must be >= 0, got {warmup_queries}.")
    if repetitions < 1:
        raise ValueError(f"repetitions must be >= 1, got {repetitions}.")

    num_q, dim = query_embeddings.shape

    # Pre-slice contiguous single-query (or micro-batch) views outside the timed
    # window so we measure search engine execution rather than slice construction,
    # while keeping each query un-preprocessed so normalization IS inside the timer.
    batches_q: list[np.ndarray] = []
    batches_ex: list[np.ndarray | None] = []
    batch_ranges: list[tuple[int, int]] = []
    for start in range(0, num_q, batch_size):
        end = min(start + batch_size, num_q)
        batches_q.append(np.ascontiguousarray(query_embeddings[start:end], dtype=np.float32))
        batches_ex.append(
            np.ascontiguousarray(exclude_ids[start:end], dtype=np.int64)
            if exclude_ids is not None
            else None
        )
        batch_ranges.append((start, end))

    num_batches = len(batches_q)

    # 1. Warmup phase: cycle through queries if `num_q < warmup_queries` so CPU
    # caches and FAISS SIMD / thread pools reach steady state before measurement.
    warmed = 0
    w_idx = 0
    while warmed < warmup_queries:
        b_idx = w_idx % num_batches
        _ = index.search(batches_q[b_idx], k=top_k, exclude_ids=batches_ex[b_idx])
        warmed += batches_q[b_idx].shape[0]
        w_idx += 1

    # 2. Timed phase: record per-query latency in milliseconds across repetitions.
    per_query_ms: list[float] = []
    found_ids = np.full((num_q, top_k), -1, dtype=np.int64)
    found_scores = np.full((num_q, top_k), np.nan, dtype=np.float32)

    for rep in range(repetitions):
        for b_idx in range(num_batches):
            q_batch = batches_q[b_idx]
            ex_batch = batches_ex[b_idx]

            t0_ns = time.perf_counter_ns()
            b_ids, b_scores = index.search(q_batch, k=top_k, exclude_ids=ex_batch)
            elapsed_ns = time.perf_counter_ns() - t0_ns

            b_len = q_batch.shape[0]
            latency_ms = (float(elapsed_ns) / 1_000_000.0) / float(b_len)
            if b_len == 1:
                per_query_ms.append(latency_ms)
            else:
                per_query_ms.extend([latency_ms] * b_len)

            if rep == repetitions - 1:
                start, end = batch_ranges[b_idx]
                found_ids[start:end] = b_ids
                found_scores[start:end] = b_scores

    samples = np.asarray(per_query_ms, dtype=np.float64)
    short_queries = int(np.sum(np.any(found_ids < 0, axis=1)))
    short_rate = float(short_queries) / float(num_q) if num_q > 0 else 0.0

    stats = {
        "mean_ms": float(np.mean(samples)),
        "p50_ms": float(np.percentile(samples, 50)),
        "p95_ms": float(np.percentile(samples, 95)),
        "p99_ms": float(np.percentile(samples, 99)),
        "short_result_rate": short_rate,
    }
    return found_ids, found_scores, stats


def benchmark_bundle(
    bundle: ArtifactBundle,
    config: dict[str, Any],
    prebuilt_index: SearchIndex | None = None,
    premeasured_build_seconds: float | None = None,
    exact_cache: ExactResultCache | None = None,
    exclude_ids: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Benchmark one `(ArtifactBundle, config)` run and return a 19-column record.

    Supports passing a `prebuilt_index` (e.g., during IVF `nprobe` or HNSW
    `ef_search` query-parameter sweeps where the index structure is built once
    and probed at multiple settings).
    """
    search_cfg = config.get("search", {})
    eval_cfg = config.get("evaluation", {})

    index_name = str(search_cfg.get("index", "hnsw")).strip().lower()
    metric = str(search_cfg.get("metric", "cosine")).strip().lower()
    cfg_normalize = bool(search_cfg.get("normalize", True))
    # True cosine always unit-normalizes copies even if config `normalize: false`.
    effective_normalized = (metric == "cosine") or cfg_normalize
    top_k = int(search_cfg.get("top_k", 10))

    batch_size = int(eval_cfg.get("batch_size", 1))
    warmup_queries = int(eval_cfg.get("warmup_queries", 100))
    repetitions = int(eval_cfg.get("repetitions", 3))

    # Automatically apply self-exclusion if query IDs overlap corpus IDs unless
    # caller explicitly passed an `exclude_ids` vector.
    resolved_exclude = exclude_ids
    if resolved_exclude is None and np.any(np.isin(bundle.query_ids, bundle.corpus_ids)):
        resolved_exclude = bundle.query_ids

    rss_before = get_process_rss_bytes()

    if prebuilt_index is None:
        index = build_index_from_config(config)
        t0_build = time.perf_counter_ns()
        index.build(bundle.corpus_embeddings, bundle.corpus_ids)
        build_seconds = float(time.perf_counter_ns() - t0_build) / 1_000_000_000.0
    else:
        index = prebuilt_index
        build_seconds = (
            float(premeasured_build_seconds)
            if premeasured_build_seconds is not None
            else 0.0
        )

    rss_after_build = get_process_rss_bytes()
    idx_bytes = estimate_index_bytes(index)

    found_ids, found_scores, lat_stats = measure_query_latency(
        index=index,
        query_embeddings=bundle.query_embeddings,
        top_k=top_k,
        exclude_ids=resolved_exclude,
        batch_size=batch_size,
        warmup_queries=warmup_queries,
        repetitions=repetitions,
    )
    rss_after_search = get_process_rss_bytes()
    peak_rss_bytes = max(rss_before, rss_after_build, rss_after_search)

    cache = exact_cache if exact_cache is not None else DEFAULT_EXACT_CACHE
    if index_name == "flat" and top_k == 10:
        exact_ids_10 = found_ids
    else:
        exact_ids_10, _ = cache.get_or_compute(
            corpus_embeddings=bundle.corpus_embeddings,
            corpus_ids=bundle.corpus_ids,
            queries=bundle.query_embeddings,
            k=10,
            metric=metric,
            normalize=cfg_normalize,
            artifact_identity=bundle.artifact_identity,
            exclude_ids=resolved_exclude,
        )

    # Evaluate @10 when top_k >= 10 (or @top_k when smaller test k is configured).
    eval_k = min(10, top_k)
    ann_rec = ann_recall_at_k(found=found_ids[:, :eval_k], exact=exact_ids_10[:, :eval_k], k=eval_k)

    if bundle.ground_truth is not None:
        sem_rec, _ = semantic_recall_at_k(
            found=found_ids[:, :eval_k],
            query_ids=bundle.query_ids,
            ground_truth=bundle.ground_truth,
            eligible_corpus_ids=bundle.corpus_ids,
            k=eval_k,
        )
    else:
        sem_rec = float("nan")

    row: dict[str, Any] = {
        "source": bundle.source,
        "encoder": bundle.encoder,
        "seed": int(bundle.seed),
        "corpus_size": int(bundle.corpus_ids.shape[0]),
        "metric": metric,
        "normalized": bool(effective_normalized),
        "index": index_name,
        "index_params": format_index_params(index),
        "query_count": int(bundle.query_ids.shape[0]),
        "semantic_recall_at_10": float(sem_rec),
        "ann_recall_at_10": float(ann_rec),
        "mean_ms": lat_stats["mean_ms"],
        "p50_ms": lat_stats["p50_ms"],
        "p95_ms": lat_stats["p95_ms"],
        "p99_ms": lat_stats["p99_ms"],
        "build_seconds": float(build_seconds),
        "index_bytes": int(idx_bytes),
        "peak_rss_bytes": int(peak_rss_bytes),
        "short_result_rate": lat_stats["short_result_rate"],
    }
    return row, found_ids, found_scores


def export_benchmark_csv(
    rows: list[dict[str, Any]],
    out_csv: str | Path,
    append: bool = False,
) -> pd.DataFrame:
    """Write benchmark rows to CSV enforcing the exact 19-column schema order."""
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    for col in BENCHMARK_CSV_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    ordered = df[BENCHMARK_CSV_COLUMNS]

    write_header = not (append and out_path.exists())
    ordered.to_csv(
        out_path,
        mode="a" if (append and out_path.exists()) else "w",
        header=write_header,
        index=False,
    )
    return ordered


def run_benchmark_from_config(
    config_path: str | Path = "configs/default.yaml",
    artifacts_dir: str | Path | None = None,
    overrides: list[str] | None = None,
    out_csv: str | Path | None = None,
) -> dict[str, Any]:
    """Load config + artifacts, run full single-query benchmark, and optionally save CSV."""
    cfg = load_config(config_path, overrides=overrides)
    data_cfg = cfg.get("data", {})
    enc_cfg = cfg.get("encoder", {})

    bundle = load_artifacts(
        artifacts_root=data_cfg.get("artifacts_root", "artifacts"),
        encoder=enc_cfg.get("type", "lstm"),
        seed=int(cfg.get("seed", 42)),
        corpus_size=data_cfg.get("corpus_size"),
        artifacts_dir=artifacts_dir,
    )
    row, _, _ = benchmark_bundle(bundle=bundle, config=cfg)
    if out_csv is not None:
        export_benchmark_csv([row], out_csv=out_csv)
    return row


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run single-query latency, memory, and recall benchmark."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=str,
        default=None,
        help="Optional override directory (e.g. artifacts/mock/10k).",
    )
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Repeatable dotted override (e.g. --override search.index=hnsw).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="results/benchmark.csv",
        help="Destination CSV path for the 19-column benchmark report.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    row = run_benchmark_from_config(
        config_path=args.config,
        artifacts_dir=args.artifacts_dir,
        overrides=args.override,
        out_csv=args.out,
    )
    print(
        f"[benchmark] index={row['index']} metric={row['metric']} "
        f"N={row['corpus_size']} Q={row['query_count']} | "
        f"ANN@10={row['ann_recall_at_10']:.4f} Sem@10={row['semantic_recall_at_10']:.4f} | "
        f"mean={row['mean_ms']:.3f}ms p50={row['p50_ms']:.3f}ms "
        f"p95={row['p95_ms']:.3f}ms p99={row['p99_ms']:.3f}ms | "
        f"build={row['build_seconds']:.3f}s bytes={row['index_bytes']} -> {args.out}"
    )


if __name__ == "__main__":
    main()
