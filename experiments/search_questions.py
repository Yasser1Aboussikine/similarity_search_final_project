"""Measurements for the project questions that involve Member 2's search indexes.

Q2 (E2) metric equivalence, Q5 (E5) scaling, Q6 (E6) incompatible spaces, Q7 (E7)
encoder ranking under approximate search. Uses Member 2's index classes unchanged and
Member 1's semantic Recall@10, always on the *test* split only.

    python -m experiments.search_questions --questions q2 q6 q7 --seeds 42 43 44
    python -m experiments.search_questions --questions q5 --seeds 42
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

from search.flat import FlatIndex
from search.hnsw import HNSWIndex
from search.ivf import IVFIndex
from search.loader import load_artifacts
from search.lsh import LSHIndex
from src.evaluation.encoder_eval import semantic_recall_at_k

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
OUT = ROOT / "results" / "member1" / "questions"
ENCODERS = ["bow", "rnn", "lstm", "gru", "transformer", "lstm_last"]
K = 10
LATENCY_QUERIES = 200
log = logging.getLogger("questions")


def gt():
    return json.loads((ART / "ground_truth.json").read_text())


def bundle(encoder, seed, size=100_000):
    return load_artifacts(artifacts_root=ART, encoder=encoder, seed=seed, corpus_size=size, split="test")


def ann_recall(found, exact):
    """Fraction of the exact top-k IDs recovered (Member 2's ANN Recall@k)."""
    hits = [len(set(f[f >= 0]) & set(e[e >= 0])) / max(1, (e >= 0).sum()) for f, e in zip(found, exact)]
    return float(np.mean(hits))


def timed_single_queries(index, queries, n=LATENCY_QUERIES):
    faiss.omp_set_num_threads(1)
    for q in queries[:5]:
        index.search(q[None], k=K)                    # warmup
    t = []
    for q in queries[:n]:
        t0 = time.perf_counter(); index.search(q[None], k=K); t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 95)), float(np.mean(t))


def restore_threads(n):
    faiss.omp_set_num_threads(n)


# --------------------------------------------------------------------------- Q2
def q2(seeds, g):
    rows = []
    for enc in ENCODERS:
        for s in seeds:
            b = bundle(enc, s)
            ref = FlatIndex(metric="cosine", normalize=True); ref.build(b.corpus_embeddings, b.corpus_ids)
            ref_ids, _ = ref.search(b.query_embeddings, k=K)
            norms = np.linalg.norm(b.corpus_embeddings, axis=1)
            for normalize in (True, False):
                for metric in ("cosine", "dot", "euclidean"):
                    idx = FlatIndex(metric=metric, normalize=normalize); idx.build(b.corpus_embeddings, b.corpus_ids)
                    ids, _ = idx.search(b.query_embeddings, k=K)
                    rows.append({
                        "encoder": enc, "seed": s, "vectors": "unit" if normalize else "raw", "metric": metric,
                        "identical_top10_lists": float(np.mean([np.array_equal(a, r) for a, r in zip(ids, ref_ids)])),
                        "identical_top10_sets": float(np.mean([set(a) == set(r) for a, r in zip(ids, ref_ids)])),
                        "top10_overlap": ann_recall(ids, ref_ids),
                        "recall_at_10": semantic_recall_at_k(b.query_ids, ids, g)[0],
                        "corpus_norm_mean": float(norms.mean()), "corpus_norm_cv": float(norms.std() / norms.mean()),
                    })
            log.info("q2 %s seed %s done", enc, s)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- Q5
def q5(seeds, g, sizes=(10_000, 100_000, 500_000)):
    rows = []
    threads = faiss.omp_get_max_threads()
    for s in seeds:
        for n in sizes:
            b = bundle("lstm", s, n)
            assert b.corpus_ids.shape[0] == n, (n, b.corpus_ids.shape)
            exact = None
            for name, idx in (("flat", FlatIndex()), ("hnsw", HNSWIndex())):
                restore_threads(threads)
                t0 = time.perf_counter(); idx.build(b.corpus_embeddings, b.corpus_ids); build = time.perf_counter() - t0
                ids, _ = idx.search(b.query_embeddings, k=K)
                if name == "flat":
                    exact = ids
                p50, p95, mean = timed_single_queries(idx, b.query_embeddings)
                rows.append({"seed": s, "corpus_size": n, "index": name, "build_seconds": build,
                             "index_mb": idx.index_bytes() / 2**20, "p50_ms": p50, "p95_ms": p95, "mean_ms": mean,
                             "ann_recall_at_10": ann_recall(ids, exact), "recall_at_10": semantic_recall_at_k(b.query_ids, ids, g)[0]})
                log.info("q5 %s", rows[-1])
                del idx
                gc.collect()
    restore_threads(threads)
    df = pd.DataFrame(rows)
    growth = []
    for (s, name), sub in df.groupby(["seed", "index"]):
        sub = sub.sort_values("corpus_size").reset_index(drop=True)
        for i in range(1, len(sub)):
            a, b = sub.loc[i - 1], sub.loc[i]
            growth.append({"seed": s, "index": name, "from": int(a.corpus_size), "to": int(b.corpus_size),
                           "data_factor": b.corpus_size / a.corpus_size,
                           "p50_factor": b.p50_ms / a.p50_ms, "build_factor": b.build_seconds / a.build_seconds,
                           "memory_factor": b.index_mb / a.index_mb,
                           "recall_change_pp": 100 * (b.recall_at_10 - a.recall_at_10)})
    return df, pd.DataFrame(growth)


# --------------------------------------------------------------------------- Q6
def q6(seeds, g, corpus="transformer", query="gru"):
    rows, diag = [], []
    for s in seeds:
        bc, bq = bundle(corpus, s), bundle(query, s)
        assert np.array_equal(bc.query_ids, bq.query_ids) and bc.corpus_embeddings.shape[1] == bq.query_embeddings.shape[1]
        for name, cls in (("hnsw", HNSWIndex), ("flat", FlatIndex)):
            idx = cls(); idx.build(bc.corpus_embeddings, bc.corpus_ids)
            for cond, qv in (("matched (transformer queries)", bc.query_embeddings), ("incompatible (gru queries)", bq.query_embeddings)):
                ids, scores = idx.search(qv, k=K)
                uniq = np.unique(ids[ids >= 0])
                counts = pd.Series(ids.ravel()).value_counts()
                rows.append({"seed": s, "index": name, "condition": cond,
                             "recall_at_10": semantic_recall_at_k(bc.query_ids, ids, g)[0],
                             "mean_top1_cosine": float(scores[:, 0].mean()),
                             "distinct_results_share": len(uniq) / ids.size,
                             "top_item_share_of_lists": float(counts.iloc[0] / ids.shape[0])})
        # Why: the same question gets unrelated coordinates in the two spaces.
        a = bc.query_embeddings / np.linalg.norm(bc.query_embeddings, axis=1, keepdims=True)
        c = bq.query_embeddings / np.linalg.norm(bq.query_embeddings, axis=1, keepdims=True)
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(a))
        # Neighbourhood structure agreement: same question's top-10 in each encoder's own space.
        ft = FlatIndex(); ft.build(bc.corpus_embeddings, bc.corpus_ids); t_ids, _ = ft.search(bc.query_embeddings, k=K)
        fg = FlatIndex(); fg.build(bq.corpus_embeddings, bq.corpus_ids); g_ids, _ = fg.search(bq.query_embeddings, k=K)
        diag.append({"seed": s,
                     "cos_same_question_transformer_vs_gru": float((a * c).sum(1).mean()),
                     "cos_random_question_pairs_within_transformer": float((a * a[perm]).sum(1).mean()),
                     "own_space_top10_overlap_transformer_vs_gru": ann_recall(t_ids, g_ids),
                     "transformer_corpus_norm_mean": float(np.linalg.norm(bc.corpus_embeddings, axis=1).mean()),
                     "gru_query_norm_mean": float(np.linalg.norm(bq.query_embeddings, axis=1).mean())})
        log.info("q6 seed %s done", s)
    return pd.DataFrame(rows), pd.DataFrame(diag)


# --------------------------------------------------------------------------- Q7
SWEEP = ([("flat", "exact", lambda s: FlatIndex())]
         + [("hnsw", f"ef_search={e}", (lambda e: lambda s: HNSWIndex(ef_search=e))(e)) for e in (8, 16, 64, 256)]
         + [("ivf", f"nprobe={p}", (lambda p: lambda s: IVFIndex(nprobe=p, seed=s))(p)) for p in (1, 4, 16, 64)]
         + [("lsh", f"bits={b},tables={t}", (lambda b, t: lambda s: LSHIndex(n_bits=b, n_tables=t, seed=s))(b, t)) for b, t in ((12, 16), (16, 16))])


def q7(seeds, g):
    rows = []
    threads = faiss.omp_get_max_threads()
    for enc in ENCODERS:
        for s in seeds:
            b = bundle(enc, s)
            exact = None
            built = {}
            for family, params, make in SWEEP:
                restore_threads(threads)
                key = family if family in ("hnsw", "ivf") else f"{family}:{params}"
                if key not in built:
                    idx = make(s); t0 = time.perf_counter(); idx.build(b.corpus_embeddings, b.corpus_ids)
                    built[key] = (idx, time.perf_counter() - t0)
                idx, build = built[key]
                if family == "hnsw":
                    idx.set_ef_search(int(params.split("=")[1]))
                elif family == "ivf":
                    idx.set_nprobe(int(params.split("=")[1]))
                ids, _ = idx.search(b.query_embeddings, k=K)
                if family == "flat":
                    exact = ids
                cands = float(getattr(idx, "last_avg_candidates", float("nan"))) if family == "lsh" else float("nan")
                p50, p95, _ = timed_single_queries(idx, b.query_embeddings, n=50 if family == "lsh" else LATENCY_QUERIES)
                rows.append({"encoder": enc, "seed": s, "index": family, "params": params, "lsh_avg_candidates": cands,
                             "recall_at_10": semantic_recall_at_k(b.query_ids, ids, g)[0],
                             "ann_recall_at_10": ann_recall(ids, exact), "p50_ms": p50, "p95_ms": p95,
                             "build_seconds": build})
            del built, idx
            gc.collect()
            pd.DataFrame(rows).to_csv(OUT / "q7_seed_level.partial.csv", index=False)
            log.info("q7 %s seed %s done", enc, s)
    restore_threads(threads)
    return pd.DataFrame(rows)


def agg(df, by, cols):
    out = df.groupby(by, sort=False)[cols].agg(["mean", lambda x: x.std(ddof=1) if len(x) > 1 else float("nan"), "count"])
    out.columns = [f"{c}_{'std' if f == '<lambda_0>' else f}" for c, f in out.columns]
    return out.reset_index()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--questions", nargs="+", default=["q2", "q5", "q6", "q7"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("search").setLevel(logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    g = gt()
    if "q2" in a.questions:
        df = q2(a.seeds, g); df.to_csv(OUT / "q2_metrics_seed_level.csv", index=False)
        agg(df, ["encoder", "vectors", "metric"], ["identical_top10_lists", "identical_top10_sets", "top10_overlap", "recall_at_10", "corpus_norm_cv"]).to_csv(OUT / "q2_metrics_summary.csv", index=False)
    if "q5" in a.questions:
        df, gr = q5(a.seeds, g); df.to_csv(OUT / "q5_scaling.csv", index=False); gr.to_csv(OUT / "q5_growth_factors.csv", index=False)
    if "q6" in a.questions:
        df, d = q6(a.seeds, g); df.to_csv(OUT / "q6_seed_level.csv", index=False); d.to_csv(OUT / "q6_diagnostics.csv", index=False)
        agg(df, ["index", "condition"], ["recall_at_10", "mean_top1_cosine", "distinct_results_share", "top_item_share_of_lists"]).to_csv(OUT / "q6_summary.csv", index=False)
    if "q7" in a.questions:
        df = q7(a.seeds, g); df.to_csv(OUT / "q7_seed_level.csv", index=False)
        agg(df, ["index", "params", "encoder"], ["recall_at_10", "ann_recall_at_10", "p50_ms", "p95_ms", "build_seconds", "lsh_avg_candidates"]).to_csv(OUT / "q7_summary.csv", index=False)


if __name__ == "__main__":
    main()
