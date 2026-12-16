"""E4: LSTM mean pooling (`lstm`) vs last-state (`lstm_last`) and max (`lstm_max`) pooling, separately trained.

Variants without trained checkpoints are skipped, so the experiment also runs with mean + last only.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import Evaluator, agg_std
from experiments.length_buckets import BUCKET_NAMES, bucket_seed_rows, query_buckets, summarize
from src.utils import write_json

VARIANTS = ("lstm", "lstm_last", "lstm_max")
GROUPS = {"long (>=17)": ["17-32", "33+"], "all": BUCKET_NAMES}


def run(ev: Evaluator, seeds: list[int], variants: tuple[str, ...] = VARIANTS) -> pd.DataFrame:
    out = ev.paths.results / "e4_pooling"
    out.mkdir(parents=True, exist_ok=True)
    buckets = query_buckets(ev)
    variants = tuple(v for v in variants if (ev.paths.checkpoints / v).exists())
    seed_df = bucket_seed_rows(ev, "E4", variants, seeds, buckets, GROUPS)
    seed_df.to_csv(out / "seed_level.csv", index=False)
    summary = summarize(seed_df)
    summary.to_csv(out / "summary.csv", index=False)

    # Paired (same seed) differences: mean pooling minus each other pooling, per bucket/group.
    a = variants[0]
    paired = []
    for b in variants[1:]:
        for bucket in BUCKET_NAMES + list(GROUPS):
            sa = seed_df[(seed_df["variant"] == a) & (seed_df["length_bucket"] == bucket)].set_index("seed")["recall_at_10"]
            sb = seed_df[(seed_df["variant"] == b) & (seed_df["length_bucket"] == bucket)].set_index("seed")["recall_at_10"]
            d = (sa - sb).dropna() * 100.0
            paired.append({"comparison": f"{a} - {b}", "length_bucket": bucket, "n_seeds": int(d.shape[0]),
                           "mean_diff_pp": float(d.mean()) if len(d) else float("nan"),
                           "std_diff_pp": agg_std(d.to_numpy())})
    paired_df = pd.DataFrame(paired)
    paired_df.to_csv(out / "paired_differences.csv", index=False)
    write_json(out / "info.json", {"variants": list(variants), "seeds": seeds, "split": ev.split, "corpus_size": ev.corpus_size,
                                   "bucket_counts": buckets["length_bucket"].value_counts().to_dict()})
    _plot(summary, buckets, out / "e4_pooling.png", variants)
    return paired_df


def _plot(summary: pd.DataFrame, buckets: pd.DataFrame, path: Path, variants) -> None:
    cats = BUCKET_NAMES + list(GROUPS)
    s = summary[summary["n_seeds"] > 0]
    if s.empty:
        return
    counts = buckets["length_bucket"].value_counts()
    n_of = {b: int(counts.get(b, 0)) for b in BUCKET_NAMES}
    n_of["long (>=17)"] = n_of["17-32"] + n_of["33+"]
    n_of["all"] = int(len(buckets))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = np.arange(len(cats))
    w = 0.8 / len(variants)
    for i, variant in enumerate(variants):
        g = s[s["variant"] == variant].set_index("length_bucket").reindex(cats)
        ax.bar(x + (i - (len(variants) - 1) / 2) * w, g["mean_recall_at_10"], w, yerr=g["std_recall_at_10"].fillna(0), capsize=4,
               label=f"{variant} ({'mean' if variant == 'lstm' else variant.split('_')[-1]} pooling)")
    ax.set_xticks(x, [f"{c}\n(n={n_of[c]})" for c in cats])
    ax.set_xlabel("Original query length bucket (tokens)")
    ax.set_ylabel("Semantic Recall@10 (test)")
    ax.set_title("E4: LSTM pooling (mean / last / max), mean ± sample std over seeds")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
