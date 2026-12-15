"""E3: Recall@10 by original (pre-truncation) query length bucket."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import LENGTH_BUCKETS, SEED_LEVEL_COLUMNS, Evaluator, agg_std, bucket_of
from src.utils import write_json

DEFAULT_VARIANTS = ("rnn", "lstm", "gru", "transformer", "bow")
BUCKET_NAMES = [b[0] for b in LENGTH_BUCKETS]


def query_buckets(ev: Evaluator) -> pd.DataFrame:
    """Assign each test query to one bucket once (same for every encoder and seed)."""
    orig = ev.data.cache.original_lengths(ev.query_ids)
    ret = ev.data.cache.retained_lengths(ev.query_ids)
    return pd.DataFrame({
        "qid": ev.query_ids, "original_length": orig, "retained_length": ret,
        "truncated": orig > ret, "length_bucket": [bucket_of(int(n)) for n in orig],
    })


def bucket_seed_rows(ev: Evaluator, experiment: str, variants, seeds, buckets: pd.DataFrame, extra_groups: dict[str, list[str]] | None = None) -> pd.DataFrame:
    rows = []
    groups = {b: [b] for b in BUCKET_NAMES}
    groups.update(extra_groups or {})
    for variant in variants:
        for seed in seeds:
            df = ev.results(variant, seed, "original")
            if df is not None:
                df = df.drop(columns=["original_length"]).merge(buckets[["qid", "original_length", "length_bucket"]], on="qid")
            for gname, members in groups.items():
                sub = df[df["length_bucket"].isin(members)] if df is not None else None
                row = ev.seed_row(experiment, variant, seed, "original", gname, sub if sub is None or len(sub) else None)
                if sub is not None and len(sub) == 0:
                    row.update(n_queries=0, recall_at_10=float("nan"), status="empty_bucket")
                rows.append(row)
    return pd.DataFrame(rows, columns=SEED_LEVEL_COLUMNS)


def summarize(seed_df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (variant, bucket), g in seed_df.groupby(["variant", "length_bucket"], sort=False):
        vals = g["recall_at_10"].dropna().to_numpy()
        out.append({
            "variant": variant, "length_bucket": bucket, "n_seeds": int(vals.size),
            "n_queries": int(g["n_queries"].max()),
            "mean_recall_at_10": float(vals.mean()) if vals.size else float("nan"),
            "std_recall_at_10": agg_std(vals),
        })
    return pd.DataFrame(out)


def run(ev: Evaluator, seeds: list[int], variants: tuple[str, ...] = DEFAULT_VARIANTS) -> pd.DataFrame:
    out = ev.paths.results / "e3_length_buckets"
    out.mkdir(parents=True, exist_ok=True)
    buckets = query_buckets(ev)
    buckets.to_csv(out / "query_buckets.csv", index=False)
    seed_df = bucket_seed_rows(ev, "E3", variants, seeds, buckets, {"all": BUCKET_NAMES})
    seed_df.to_csv(out / "seed_level.csv", index=False)
    summary = summarize(seed_df)
    summary.to_csv(out / "summary.csv", index=False)
    counts = buckets["length_bucket"].value_counts().reindex(BUCKET_NAMES).fillna(0).astype(int)
    write_json(out / "info.json", {
        "bucket_counts": counts.to_dict(), "truncated_queries": int(buckets["truncated"].sum()),
        "max_original_length": int(buckets["original_length"].max()), "seeds": seeds,
        "split": ev.split, "corpus_size": ev.corpus_size,
        "note": "Buckets use original token length before truncation to 64; models see at most 64 tokens.",
    })
    _plot(summary, counts, out / "e3_length_buckets.png")
    return summary


def _plot(summary: pd.DataFrame, counts: pd.Series, path: Path) -> None:
    s = summary[(summary["length_bucket"].isin(BUCKET_NAMES)) & (summary["n_seeds"] > 0)]
    if s.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(BUCKET_NAMES))
    for variant, g in s.groupby("variant", sort=False):
        g = g.set_index("length_bucket").reindex(BUCKET_NAMES)
        style = "--" if variant == "bow" else "-"
        ax.errorbar(x, g["mean_recall_at_10"], yerr=g["std_recall_at_10"].fillna(0), marker="o", capsize=4, linestyle=style, label=variant)
    ax.set_xticks(x, [f"{b}\n(n={counts[b]})" for b in BUCKET_NAMES])
    ax.set_xlabel("Original query length in tokens (before truncation)")
    ax.set_ylabel("Semantic Recall@10 (test)")
    ax.set_title("E3: recall by query length, mean ± sample std over seeds")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
