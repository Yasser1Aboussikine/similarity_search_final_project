"""Figures for the 4-page report (docs/REPORT.md), built only from saved result CSVs.

    python -m experiments.report_figures        # writes docs/figures/fig1_recall_latency.png, fig2_experiments.png

Fig. 1 (required by the brief): Recall@10 vs single-query latency, one curve per encoder x index
(test split, 100k corpus, mean over 3 seeds). Small multiples: one panel per encoder, one hue per index.
Fig. 2: (a) word-shuffle drop, (b) recall by query length, (c) LSTM pooling, (d) 10k -> 500k scaling.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Reference categorical palette (validated, light mode), assigned in fixed slot order.
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#8a8a8a"
ENCODER_COLOR = {"lstm": SLOT[0], "gru": SLOT[1], "rnn": SLOT[2], "bow": SLOT[3], "transformer": SLOT[4]}
INDEX_COLOR = {"hnsw": SLOT[0], "ivf": SLOT[1], "lsh": SLOT[2]}
POOL_COLOR = {"lstm": SLOT[0], "lstm_last": SLOT[1], "lstm_max": SLOT[2]}
NAMES = {"lstm": "LSTM", "gru": "GRU", "rnn": "RNN", "bow": "BoW", "transformer": "Transformer",
         "lstm_last": "LSTM-last", "lstm_max": "LSTM-max"}
ENCODER_ORDER = ["lstm", "gru", "rnn", "bow", "transformer", "lstm_last"]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.markersize": 4.5, "savefig.dpi": 220, "font.family": "DejaVu Sans",
})


def _param_value(p: str) -> float:
    return float(p.split("=")[1].split(",")[0]) if "=" in p else 0.0


def fig1(res: Path, out: Path) -> None:
    d = pd.read_csv(res / "member1/questions/q7_summary.csv")
    encs = [e for e in ENCODER_ORDER if e in set(d["encoder"])]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.1), sharex=True, sharey=True)
    for ax, enc in zip(axes.flat, encs):
        e = d[d["encoder"] == enc]
        for idx in ("hnsw", "ivf", "lsh"):
            s = e[e["index"] == idx].assign(v=lambda x: x["params"].map(_param_value)).sort_values("v")
            ax.plot(s["p50_ms_mean"], s["recall_at_10_mean"], "-o", color=INDEX_COLOR[idx], label=idx.upper(),
                    markeredgecolor="white", markeredgewidth=0.8)
        f = e[e["index"] == "flat"].iloc[0]
        ax.plot(f["p50_ms_mean"], f["recall_at_10_mean"], "s", color=TEXT, markersize=5.5, label="Flat (exact)",
                markeredgecolor="white", markeredgewidth=0.8)
        ax.set_title(NAMES[enc], loc="left", fontweight="bold")
        ax.set_xscale("log")
    for ax in axes[1]:
        ax.set_xlabel("Search latency p50 (ms, 1 thread, log)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Semantic Recall@10")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "fig1_recall_latency.png")
    plt.close(fig)


def fig2(res: Path, out: Path) -> None:
    fig, ((a, b), (c, dd)) = plt.subplots(2, 2, figsize=(7.2, 4.6))

    # (a) word-shuffle drop
    e1 = pd.read_csv(res / "member1/e1_word_shuffle/summary.csv").set_index("variant")
    order = [v for v in ["bow", "rnn", "transformer", "gru", "lstm"] if v in e1.index]
    y = np.arange(len(order))
    a.barh(y, e1.loc[order, "mean_drop_pp"], xerr=e1.loc[order, "std_drop_pp"], color=SLOT[0], height=0.6,
           error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
    a.set_yticks(y, [NAMES[v] for v in order])
    for yi, v in zip(y, order):
        a.text(e1.loc[v, "mean_drop_pp"] + e1.loc[v, "std_drop_pp"] + 0.3, yi, f"{e1.loc[v, 'mean_drop_pp']:.1f}",
               va="center", fontsize=7, color=TEXT)
    a.set_xlabel("Recall@10 drop when query words are shuffled (pts)")
    a.set_title("(a) Word order", loc="left", fontweight="bold")
    a.grid(axis="y", visible=False)

    # (b) recall by length bucket
    e3 = pd.read_csv(res / "member1/e3_length_buckets/summary.csv")
    bk = ["1-8", "9-16", "17-32"]
    for v in ["lstm", "gru", "rnn", "bow", "transformer"]:
        s = e3[e3["variant"] == v].set_index("length_bucket").reindex(bk)
        b.errorbar(range(len(bk)), s["mean_recall_at_10"], yerr=s["std_recall_at_10"], marker="o", color=ENCODER_COLOR[v],
                   capsize=2, label=NAMES[v], markeredgecolor="white", markeredgewidth=0.8)
    n = e3[e3["variant"] == "lstm"].set_index("length_bucket")["n_queries"]
    b.set_xticks(range(len(bk)), [f"{x} tokens\n(n={int(n[x])})" for x in bk])
    b.set_ylabel("Recall@10")
    b.set_title("(b) Query length", loc="left", fontweight="bold")
    b.legend(frameon=False, ncol=2, loc="lower left")

    # (c) LSTM pooling by length
    e4 = pd.read_csv(res / "member1/e4_pooling/summary.csv")
    pools = [v for v in ["lstm", "lstm_last", "lstm_max"] if v in set(e4["variant"])]
    w = 0.8 / len(pools)
    for i, v in enumerate(pools):
        s = e4[e4["variant"] == v].set_index("length_bucket").reindex(bk)
        c.bar(np.arange(len(bk)) + (i - (len(pools) - 1) / 2) * w, s["mean_recall_at_10"], w * 0.92,
              yerr=s["std_recall_at_10"], color=POOL_COLOR[v], label={"lstm": "mean", "lstm_last": "last state",
              "lstm_max": "max"}[v], error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2})
    c.set_xticks(range(len(bk)), [f"{x} tokens" for x in bk])
    c.set_ylabel("Recall@10")
    c.set_ylim(0, 1)
    c.set_title("(c) LSTM pooling", loc="left", fontweight="bold")
    c.legend(frameon=False, ncol=len(pools), loc="upper right")
    c.grid(axis="x", visible=False)

    # (d) scaling 10k -> 500k
    q5 = pd.read_csv(res / "member1/questions/q5_scaling.csv")
    g = q5.groupby(["index", "corpus_size"]).agg(p50=("p50_ms", "mean"), p50s=("p50_ms", "std"),
                                                 build=("build_seconds", "mean")).reset_index()
    for idx, col in (("flat", TEXT), ("hnsw", SLOT[0])):
        s = g[g["index"] == idx]
        dd.errorbar(s["corpus_size"], s["p50"], yerr=s["p50s"], marker="o", color=col, capsize=2,
                    label={"flat": "brute force (Flat)", "hnsw": "HNSW"}[idx], markeredgecolor="white", markeredgewidth=0.8)
        last = s.iloc[-1]
        dd.annotate(f"{last['p50']:.1f} ms (build {last['build']:.0f} s)", (last["corpus_size"], last["p50"]),
                    xytext=(-8, 0 if idx == "flat" else -11), textcoords="offset points", ha="right", va="center",
                    fontsize=6.5, color=TEXT)
    dd.axhline(50, color=SLOT[7], linewidth=1, linestyle="--")
    dd.text(10_500, 55, "50 ms target", fontsize=6.5, color=TEXT2)
    dd.set_xscale("log")
    dd.set_yscale("log")
    dd.set_xticks([10_000, 100_000, 500_000], ["10k", "100k", "500k"])
    dd.set_xlabel("Corpus size (LSTM, 3 seeds)")
    dd.set_ylabel("Search latency p50 (ms, log)")
    dd.set_title("(d) Scaling", loc="left", fontweight="bold")
    dd.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.9))

    fig.tight_layout()
    fig.savefig(out / "fig2_experiments.png")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig1(Path(a.results), out)
    fig2(Path(a.results), out)
    print(f"wrote {out}/fig1_recall_latency.png, {out}/fig2_experiments.png")


if __name__ == "__main__":
    main()
