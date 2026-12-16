"""End-to-end semantic search: Member 1 encoder + Member 2 index, timed as one system.

The official latency goal (<50 ms) applies to the combined system: encode the typed
question, then search the index. `search.benchmark` times search on precomputed
query vectors; this module adds the encoding step with the same single-query,
warmup and FAISS-thread policy.

    python -m src.cli query --config configs/lstm.yaml --seed 42 --text "How do I learn Python?"
    python -m src.cli query --config configs/lstm.yaml --seed 42 --benchmark 200 --corpus-size 500000
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
import torch

from search.factory import build_index_from_config, config_for_seed
from search.loader import load_artifacts
from src.config import Paths, variant_name
from src.encoders.inference import Encoder, load_encoder


class IncompatibleIndexError(ValueError):
    """The corpus vectors were not produced by the checkpoint used to encode queries."""


def build_system(
    cfg: dict[str, Any],
    root: str | Path,
    device: str = "cpu",
    corpus_size: int | None = None,
    split: str = "test",
) -> dict[str, Any]:
    """Load the encoder, its exported corpus vectors, and build the configured index."""
    paths = Paths(cfg, root)
    variant, seed = variant_name(cfg), int(cfg["seed"])
    size = int(corpus_size or cfg["data"].get("corpus_size", 100000))
    encoder = load_encoder(paths.run_dir(variant, seed), device=device, vocab_dir=paths.vocab)
    bundle = load_artifacts(
        artifacts_root=paths.artifacts, encoder=variant, seed=seed, corpus_size=size, split=split
    )
    exported = bundle.metadata.get("checkpoint_id")
    if exported != encoder.metadata.get("checkpoint_id"):
        raise IncompatibleIndexError(
            f"Corpus vectors in artifacts/embeddings/{variant}/seed_{seed} come from checkpoint "
            f"{exported}, but queries would be encoded with {encoder.metadata.get('checkpoint_id')}. "
            "Re-export the corpus with this checkpoint (see E6: mixing spaces returns garbage silently)."
        )
    index = build_index_from_config(config_for_seed(cfg, seed))
    t0 = time.perf_counter_ns()
    index.build(bundle.corpus_embeddings, bundle.corpus_ids)
    build_s = (time.perf_counter_ns() - t0) / 1e9
    return {"encoder": encoder, "bundle": bundle, "index": index, "build_seconds": build_s, "variant": variant}


def _sync(encoder: Encoder) -> None:
    if encoder.device.type == "cuda":
        torch.cuda.synchronize()


def timed_query(system: dict[str, Any], text: str, k: int = 10) -> dict[str, Any]:
    """Encode one question and search it; returns IDs, scores and per-stage milliseconds."""
    enc: Encoder = system["encoder"]
    _sync(enc)
    a = time.perf_counter_ns()
    vec = enc.encode([text])
    _sync(enc)
    b = time.perf_counter_ns()
    ids, scores = system["index"].search(vec, k=k)
    c = time.perf_counter_ns()
    return {"ids": ids[0], "scores": scores[0], "encode_ms": (b - a) / 1e6, "search_ms": (c - b) / 1e6, "end_to_end_ms": (c - a) / 1e6}


def run_queries(system: dict[str, Any], texts: list[str], corpus_text: dict[int, str], k: int = 10, threads: int = 1) -> list[dict[str, Any]]:
    """Answer typed questions (after one warmup query) and print the ranked results."""
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(threads)
    try:
        timed_query(system, texts[0], k)  # warmup: CUDA context, FAISS/OpenMP state
        results = []
        for text in texts:
            r = timed_query(system, text, k)
            results.append(r)
            print("=" * 78)
            print(f"Q: {text}")
            print(f"   encode {r['encode_ms']:.2f} ms | search {r['search_ms']:.2f} ms | end-to-end {r['end_to_end_ms']:.2f} ms")
            for rank, (cid, sc) in enumerate(zip(r["ids"], r["scores"]), start=1):
                if cid < 0:
                    continue
                print(f"  {rank:2d}. {float(sc):.3f}  {corpus_text.get(int(cid), '?')[:70]}")
        return results
    finally:
        faiss.omp_set_num_threads(previous)


def benchmark(system: dict[str, Any], query_texts: list[str], query_ids: np.ndarray, ground_truth: dict[int, list[int]], k: int = 10, warmup: int = 20, threads: int = 1) -> dict[str, Any]:
    """Single-query encode / search / end-to-end latency (p50/p95) plus semantic Recall@k."""
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(threads)
    try:
        for t in query_texts[:warmup]:
            timed_query(system, t, k)
        rows = [timed_query(system, t, k) for t in query_texts]
    finally:
        faiss.omp_set_num_threads(previous)
    recalls = []
    for qid, r in zip(query_ids, rows):
        rel = set(ground_truth.get(int(qid), []))
        if rel:
            recalls.append(len(rel & set(int(x) for x in r["ids"] if x >= 0)) / len(rel))
    out: dict[str, Any] = {"n_queries": len(rows), "recall_at_10": float(np.mean(recalls)) if recalls else float("nan"), "faiss_threads": threads}
    for stage in ("encode_ms", "search_ms", "end_to_end_ms"):
        arr = np.array([r[stage] for r in rows])
        name = stage[:-3]
        out.update({f"{name}_p50_ms": float(np.percentile(arr, 50)), f"{name}_p95_ms": float(np.percentile(arr, 95)), f"{name}_mean_ms": float(arr.mean())})
    out["under_50ms_p95"] = bool(out["end_to_end_p95_ms"] < 50.0)
    return out


def main_query(cfg: dict[str, Any], root: str | Path, device: str, texts: list[str], n_benchmark: int, corpus_size: int | None, k: int = 10) -> dict[str, Any]:
    threads = int(cfg.get("evaluation", {}).get("cpu_threads", 1))
    system = build_system(cfg, root, device=device, corpus_size=corpus_size, split="test")
    bundle = system["bundle"]
    paths = Paths(cfg, root)
    search_cfg = cfg.get("search", {})
    summary: dict[str, Any] = {
        "variant": system["variant"], "seed": int(cfg["seed"]), "device": str(system["encoder"].device),
        "corpus_size": int(bundle.corpus_ids.shape[0]), "index": search_cfg.get("index"),
        "index_params": search_cfg.get(str(search_cfg.get("index")), {}), "build_seconds": system["build_seconds"],
    }
    print(f"[query] {summary['variant']} seed {summary['seed']} | {summary['index']} over N={summary['corpus_size']} "
          f"(built in {system['build_seconds']:.1f} s) | encoder on {summary['device']} | FAISS threads {threads}")
    if texts:
        corpus = pd.read_csv(paths.artifacts / "corpus.csv", keep_default_na=False)
        corpus_text = dict(zip(corpus["qid"].astype(int), corpus["text"].astype(str)))
        run_queries(system, texts, corpus_text, k=k, threads=threads)
    if n_benchmark > 0:
        queries = pd.read_csv(paths.artifacts / "queries.csv", keep_default_na=False).set_index("qid")["text"]
        qids = bundle.query_ids[:n_benchmark]
        res = benchmark(system, queries.reindex(qids).tolist(), qids, bundle.ground_truth or {}, k=k, threads=threads)
        summary["benchmark"] = res
        print(f"[query] {res['n_queries']} test queries | Recall@10 {res['recall_at_10']:.4f} | "
              f"encode p50/p95 {res['encode_p50_ms']:.2f}/{res['encode_p95_ms']:.2f} ms | "
              f"search {res['search_p50_ms']:.2f}/{res['search_p95_ms']:.2f} ms | "
              f"end-to-end {res['end_to_end_p50_ms']:.2f}/{res['end_to_end_p95_ms']:.2f} ms | "
              f"<50 ms at p95: {res['under_50ms_p95']}")
    return summary


def _fit(text: str, width: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= width else text[: width - 3] + "..."


def compare_encoders(
    cfgs: list[dict[str, Any]],
    root: str | Path,
    device: str = "cpu",
    texts: list[str] | None = None,
    qids: list[int] | None = None,
    k: int = 5,
    corpus_size: int | None = None,
    width: int = 52,
) -> list[dict[str, Any]]:
    """Side-by-side demo: the same question, top-k from several encoders (same corpus, same index type).

    With `qids` (test/validation query IDs) the labelled duplicates are marked with "*".
    """
    paths = Paths(cfgs[0], root)
    corpus = pd.read_csv(paths.artifacts / "corpus.csv", keep_default_na=False)
    corpus_text = dict(zip(corpus["qid"].astype(int), corpus["text"].astype(str)))
    items: list[tuple[str, set[int]]] = [(t, set()) for t in (texts or [])]
    if qids:
        import json

        queries = pd.read_csv(paths.artifacts / "queries.csv", keep_default_na=False).set_index("qid")["text"]
        gt = json.loads((paths.artifacts / "ground_truth.json").read_text(encoding="utf-8"))
        for q in qids:
            if int(q) not in queries.index:
                raise KeyError(f"qid {q} is not a validation/test query (see artifacts/queries.csv).")
            items.append((str(queries[int(q)]), set(map(int, gt.get(str(int(q)), [])))))
    if not items:
        raise ValueError("Give at least one --text or --qid.")

    systems = [build_system(c, root, device=device, corpus_size=corpus_size, split="test") for c in cfgs]
    names = [f"{s['variant']} (seed {int(c['seed'])}, {c['search']['index']})" for s, c in zip(systems, cfgs)]
    out = []
    for text, relevant in items:
        results = [timed_query(s, text, k) for s in systems]
        print("=" * (len(systems) * (width + 12)))
        print(f"Q: {text}")
        if relevant:
            print(f"   labelled duplicates in the corpus: {len(relevant)}   (* = labelled duplicate)")
        print("".join(f"   {n:<{width + 12}}" for n in names))
        for rank in range(k):
            cells = []
            for r in results:
                cid, sc = int(r["ids"][rank]), float(r["scores"][rank])
                mark = "*" if cid in relevant else " "
                cells.append(f"{rank + 1:>2}. {mark} {sc:.3f} {_fit(corpus_text.get(cid, '?'), width)}")
            print("".join(f"   {c:<{width + 12}}" for c in cells))
        if relevant:
            print("".join(f"   {'hits in top ' + str(k) + ': ' + str(sum(int(x) in relevant for x in r['ids'][:k])) + '/' + str(len(relevant)):<{width + 12}}" for r in results))
        out.append({"text": text, "results": {n: [int(x) for x in r["ids"]] for n, r in zip(names, results)}})
    return out
