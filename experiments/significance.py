"""Confidence intervals and paired comparisons for test Recall@10 (no recomputation).

Reads the saved per-query results (`results/member1/per_query/<variant>/seed_<s>/original_test_100000.jsonl`),
averages each query's recall over the seeds, then bootstraps over queries:

* per variant: mean Recall@10 with a 95 % percentile-bootstrap CI (query sampling uncertainty);
* per pair of variants: the paired difference (same queries), its 95 % CI and a two-sided bootstrap p-value.

Paired resampling keeps each query's two scores together, so easy/hard queries cancel out and the
comparison is much tighter than comparing two independent CIs.

    python -m experiments.significance            # writes results/member1/significance/*.csv
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

VARIANTS = ("lstm", "gru", "rnn", "bow", "transformer", "lstm_last", "lstm_max")


def load_per_query(root: Path, variant: str, seeds: list[int]) -> pd.Series | None:
    """Mean over seeds of each test query's Recall@10 (index = query id)."""
    cols = []
    for s in seeds:
        path = root / "results/member1/per_query" / variant / f"seed_{s}" / "original_test_100000.jsonl"
        if not path.exists():
            return None
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        key = "query_id" if "query_id" in rows[0] else "qid"
        cols.append(pd.Series({int(r[key]): float(r["recall_at_10"]) for r in rows}))
    return pd.concat(cols, axis=1).mean(axis=1).sort_index()


def bootstrap_means(values: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    idx = rng.integers(0, values.shape[0], size=(n_boot, values.shape[0]))
    return values[idx].mean(axis=1)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--rng-seed", type=int, default=0)
    a = ap.parse_args(argv)
    root = Path(a.root)
    rng = np.random.default_rng(a.rng_seed)

    data = {v: s for v in VARIANTS if (s := load_per_query(root, v, a.seeds)) is not None}
    ids = None
    for s in data.values():
        ids = s.index if ids is None else ids
        if not s.index.equals(ids):
            raise ValueError("Variants were not evaluated on the same test queries.")

    rows = []
    for v, s in data.items():
        boots = bootstrap_means(s.to_numpy(), a.n_boot, rng)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        rows.append({"variant": v, "n_queries": len(s), "recall_at_10": s.mean(), "ci95_low": lo, "ci95_high": hi,
                     "query_std_error": s.std(ddof=1) / np.sqrt(len(s))})
    per_variant = pd.DataFrame(rows).sort_values("recall_at_10", ascending=False)

    pairs = []
    order = list(per_variant["variant"])
    for x, y in itertools.combinations(order, 2):
        diff = (data[x] - data[y]).to_numpy()
        boots = bootstrap_means(diff, a.n_boot, rng)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = 2 * min(np.mean(boots <= 0), np.mean(boots >= 0))
        pairs.append({"better": x, "worse": y, "difference": diff.mean(), "ci95_low": lo, "ci95_high": hi,
                      "p_value": min(1.0, p), "significant_at_5pct": bool(lo > 0 or hi < 0),
                      "queries_better": int((diff > 0).sum()), "queries_worse": int((diff < 0).sum())})
    paired = pd.DataFrame(pairs)

    out = root / "results/member1/significance"
    out.mkdir(parents=True, exist_ok=True)
    per_variant.to_csv(out / "recall_ci.csv", index=False)
    paired.to_csv(out / "paired_differences.csv", index=False)
    pd.set_option("display.width", 200)
    print(per_variant.round(4).to_string(index=False))
    print()
    print(paired.round(4).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
