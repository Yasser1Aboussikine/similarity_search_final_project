"""E1: query word-order sensitivity (original vs shuffled test queries, frozen checkpoints)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import SEED_LEVEL_COLUMNS, Evaluator, agg_std
from src.utils import write_json

DEFAULT_VARIANTS = ("bow", "rnn", "lstm", "gru", "transformer")


def run(ev: Evaluator, seeds: list[int], variants: tuple[str, ...] = DEFAULT_VARIANTS) -> pd.DataFrame:
    out = ev.paths.results / "e1_word_shuffle"
    out.mkdir(parents=True, exist_ok=True)
    seed_rows, per_query = [], []
    for variant in variants:
        for seed in seeds:
            orig = ev.results(variant, seed, "original")
            shuf = ev.results(variant, seed, "shuffled")
            seed_rows.append(ev.seed_row("E1", variant, seed, "original", "all", orig))
            seed_rows.append(ev.seed_row("E1", variant, seed, "shuffled", "all", shuf))
            if orig is not None and shuf is not None:
                for df in (orig, shuf):
                    per_query.append(df.assign(experiment="E1"))
    seed_df = pd.DataFrame(seed_rows, columns=SEED_LEVEL_COLUMNS)
    seed_df.to_csv(out / "seed_level.csv", index=False)
    if per_query:
        pd.concat(per_query).to_json(out / "per_query.jsonl", orient="records", lines=True)

    summary = []
    for variant in variants:
        s = seed_df[seed_df["variant"] == variant]
        o = s[s["condition"] == "original"].set_index("seed")["recall_at_10"]
        sh = s[s["condition"] == "shuffled"].set_index("seed")["recall_at_10"]
        paired = (o - sh).dropna()
        drop_pp = 100.0 * paired.to_numpy()
        valid_o = o.dropna()
        rel = (paired / valid_o.reindex(paired.index)).replace([np.inf, -np.inf], np.nan) * 100.0
        n_unchanged = None
        if per_query:
            pq = pd.concat(per_query)
            q = pq[(pq["variant"] == variant) & (pq["condition"] == "shuffled")]
            if len(q):
                n_unchanged = int(q.groupby("qid")["unchanged_by_shuffle"].first().sum())
        summary.append({
            "variant": variant, "n_seeds": int(paired.shape[0]),
            "mean_recall_original": float(valid_o.mean()) if len(valid_o) else float("nan"),
            "std_recall_original": agg_std(valid_o.to_numpy()),
            "mean_recall_shuffled": float(sh.dropna().mean()) if len(sh.dropna()) else float("nan"),
            "std_recall_shuffled": agg_std(sh.dropna().to_numpy()),
            "mean_drop_pp": float(drop_pp.mean()) if drop_pp.size else float("nan"),
            "std_drop_pp": agg_std(drop_pp),
            "mean_relative_drop_pct": float(rel.mean()) if len(rel.dropna()) else float("nan"),
            "n_queries": int(s["n_queries"].max()) if len(s) else 0,
            "queries_unchanged_by_shuffle": n_unchanged,
            "deterministic": variant == "bow",
        })
    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out / "summary.csv", index=False)
    _plot(summary_df, out / "e1_word_shuffle.png")
    write_json(out / "info.json", {"seeds": seeds, "variants": list(variants), "split": ev.split, "corpus_size": ev.corpus_size})
    return summary_df


def _plot(summary: pd.DataFrame, path: Path) -> None:
    s = summary[summary["n_seeds"] > 0]
    if s.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(s))
    w = 0.38
    axes[0].bar(x - w / 2, s["mean_recall_original"], w, yerr=s["std_recall_original"].fillna(0), capsize=4, label="original order")
    axes[0].bar(x + w / 2, s["mean_recall_shuffled"], w, yerr=s["std_recall_shuffled"].fillna(0), capsize=4, label="shuffled order")
    axes[0].set_xticks(x, s["variant"])
    axes[0].set_ylabel("Semantic Recall@10 (test)")
    axes[0].set_title("E1: original vs shuffled query word order")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(x, s["mean_drop_pp"], 0.55, yerr=s["std_drop_pp"].fillna(0), capsize=4, color="#c2410c")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_xticks(x, s["variant"])
    axes[1].set_ylabel("Recall@10 drop (percentage points)")
    axes[1].set_title("E1: paired drop, mean ± sample std over seeds")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
