"""Miniature synthetic QQP + fake GloVe fixture and the end-to-end CPU smoke pipeline.

The fixture exercises positive/negative labels, repeated and reversed pairs,
identical text under different IDs, a reused ID with different text, missing text,
conflicting labels, positive chains, singletons, Unicode normalization, long
(>64-token) questions and non-contiguous IDs. A smoke pass proves interfaces work
end to end; it says nothing about real QQP quality or throughput. All artifacts are
marked `source: synthetic` and live outside the real `artifacts/` directory.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

GENERIC = ["what", "how", "is", "the", "best", "way", "to", "do", "i", "a", "why", "can", "should", "my", "for", "in", "of", "not", "don't", "are"]


def make_fixture(out_dir: str | Path, n_topics: int = 600, seed: int = 0, dim: int = 300) -> dict[str, Path]:
    """Write `questions.csv` (QQP schema) and a fake `glove.txt` into out_dir."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Topics draw 4 words from a shared pool so held-out questions reuse words seen in
    # training (the vocabulary is train-only); one pool word is absent from GloVe (-> <UNK>).
    pool = [f"w{i}" for i in range(max(40, n_topics // 3))]
    topic_words = [list(rng.choice(pool, size=4, replace=False)) for _ in range(n_topics)]

    def question(t: int, extra: int = 0) -> str:
        words = list(rng.choice(topic_words[t], size=3, replace=False)) + list(rng.choice(GENERIC, size=3 + extra))
        rng.shuffle(words)
        return " ".join(words) + " ?"

    rows: list[list[Any]] = []
    next_qid = [7]

    def new_qid() -> int:
        q = next_qid[0]
        next_qid[0] += 3  # non-contiguous IDs
        return q

    clusters: list[list[tuple[int, str]]] = []
    for t in range(n_topics):
        size = int(rng.integers(2, 5)) if t % 5 else 1  # every 5th topic is a singleton
        clusters.append([(new_qid(), question(t, extra=int(rng.integers(0, 4)))) for _ in range(size)])
    pid = 0
    for c in clusters:
        for (qa, ta), (qb, tb) in zip(c, c[1:]):  # positive chains
            rows.append([pid, qa, qb, ta, tb, 1]); pid += 1
    for i, c in enumerate(clusters):  # negatives to two other topics
        for j in rng.choice(len(clusters), size=2, replace=False):
            if j != i:
                qa, ta = c[0]
                qb, tb = clusters[j][-1]
                rows.append([pid, qa, qb, ta, tb, 0]); pid += 1

    (q1, t1), (q2, t2) = clusters[1][0], clusters[1][1]
    rows.append([pid, q1, q2, t1, t2, 1]); pid += 1                       # repeated identical pair
    rows.append([pid, q2, q1, t2, t1, 1]); pid += 1                       # reversed edge
    dup_id = new_qid()
    rows.append([pid, dup_id, clusters[2][0][0], clusters[2][1][1], clusters[2][0][1], 1]); pid += 1  # same text, new ID
    (c1, ct1), (c2, ct2) = clusters[3][0], clusters[4][0]
    rows.append([pid, c1, c2, ct1, ct2, 0]); pid += 1                     # conflicting labels on one edge
    rows.append([pid, c1, c2, ct1, ct2, 1]); pid += 1
    rows.append([pid, clusters[6][0][0], new_qid(), clusters[6][0][1], "", 0]); pid += 1  # missing text
    rows.append([pid, clusters[7][0][0], clusters[7][0][0], clusters[7][0][1], clusters[7][0][1], 0]); pid += 1  # negative self-pair
    reused = clusters[8][0][0]
    rows.append([pid, reused, clusters[9][0][0], "completely different text reusing an id ?", clusters[9][0][1], 0]); pid += 1  # ID reuse
    long_text = " ".join(rng.choice(GENERIC, size=80)) + " " + " ".join(topic_words[11][:2]) + " ?"
    rows.append([pid, new_qid(), clusters[11][0][0], long_text, clusters[11][0][1], 0]); pid += 1  # >64 tokens
    nfd_text = "Cafe\u0301   menu\t" + topic_words[12][0] + "  ?"  # decomposed e + combining acute
    rows.append([pid, new_qid(), clusters[12][0][0], nfd_text, clusters[12][0][1], 0]); pid += 1  # Unicode NFC

    qpath = out / "questions.csv"
    with qpath.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "qid1", "qid2", "question1", "question2", "is_duplicate"])
        w.writerows(rows)

    # Fake GloVe: topic words share a topic direction; generic words are random.
    gpath = out / "glove.txt"
    with gpath.open("w", encoding="utf-8", newline="\n") as fh:
        for wd in pool[1:]:  # pool[0] deliberately missing -> <UNK>
            vec = rng.standard_normal(dim)
            fh.write(wd + " " + " ".join(f"{v:.5f}" for v in vec) + "\n")
        for wd in GENERIC + ["?", "café", "menu", "completely", "different", "text", "reusing", "an", "id"]:
            vec = 0.5 * rng.standard_normal(dim)
            fh.write(wd + " " + " ".join(f"{v:.5f}" for v in vec) + "\n")
    return {"qqp": qpath, "glove": gpath}


def smoke_overrides(root: Path) -> list[str]:
    return [
        f"data.qqp_path={(root / 'raw' / 'questions.csv').as_posix()}",
        f"data.glove_path={(root / 'raw' / 'glove.txt').as_posix()}",
        "data.processed_dir=processed",
        "data.artifacts_root=artifacts",
        "data.validation_queries=20",
        "data.test_queries=20",
        "data.subset_sizes=[200, 600, 1500]",
        "data.corpus_size=600",
        "data.min_train_pairs=50",
        "data.max_group_fraction=0.5",
        "data.source=synthetic",
        "paths.checkpoints_root=checkpoints",
        "paths.results_root=results",
        "paths.vocab_dir=processed/vocab",
        "training.max_epochs=2",
        "training.max_steps_per_epoch=4",
        "training.batch_size=16",
        "training.gpu_budget_minutes_per_seed=10",
        "evaluation.inference_batch_size=64",
    ]


def run_smoke(work_dir: str | Path, config_dir: str | Path = "configs", device: str = "cpu", seeds: tuple[int, ...] = (42, 43)) -> dict[str, Any]:
    """Run the full Member 1 pipeline on the synthetic fixture inside `work_dir`."""
    from experiments import length_buckets, pooling_comparison, word_shuffle
    from experiments.common import Evaluator
    from src.cli import prepare_data, prepare_vocab
    from src.config import load_config
    from src.encoders.inference import load_encoder
    from src.evaluation.encoder_eval import EvalData, encode_ids, evaluate
    from src.export import export_variant, validate_export
    from src.training.trainer import train_variant

    root = Path(work_dir)
    cdir = Path(config_dir)
    make_fixture(root / "raw")
    overrides = smoke_overrides(root)
    base = load_config(cdir / "base.yaml", overrides=overrides)
    report: dict[str, Any] = {"source": "synthetic", "work_dir": root.as_posix()}
    report["cleaning"] = prepare_data(base, root)["counts"]
    report["vocab_size"] = prepare_vocab(base, root)["vocab_size"]

    data = None
    report["runs"] = {}
    for variant in ("bow", "rnn", "lstm", "gru", "transformer", "lstm_last"):
        for seed in seeds:
            cfg = load_config(cdir / f"{variant}.yaml", overrides=overrides, seed=seed)
            if data is None:
                from src.config import Paths

                p = Paths(cfg, root)
                data = EvalData.load(p.artifacts, p.vocab)
            meta = train_variant(cfg, root, device=device, eval_data=data)
            report["runs"][f"{variant}/seed_{seed}"] = {"status": meta["status"], "val_recall": meta.get("best_validation_recall_at_10")}
            if seed == seeds[0]:
                enc = load_encoder(root / "checkpoints" / variant / f"seed_{seed}", device=device)
                res = evaluate(enc, data, "validation", 600)
                again = load_encoder(root / "checkpoints" / variant / f"seed_{seed}", device=device)
                ids = data.query_ids("validation")[:5]
                if not np.allclose(encode_ids(enc, data.cache, ids), encode_ids(again, data.cache, ids), atol=1e-6):
                    raise AssertionError(f"Save/reload inference mismatch for {variant}.")
                report["runs"][f"{variant}/seed_{seed}"]["reload_val_recall"] = res["recall_at_k"]
            export_variant(cfg, root, device=device, corpus_size=600)
            validate_export(root / "artifacts" / "embeddings" / variant / f"seed_{seed}", root / "artifacts")

    # Integration gate: Member 2's loader + Flat index reproduce Member 1's exact recall.
    from search.flat import FlatIndex
    from search.loader import load_artifacts
    from src.evaluation.encoder_eval import semantic_recall_at_k

    bundle = load_artifacts(artifacts_root=root / "artifacts", encoder="lstm", seed=seeds[0], corpus_size=600, split="test")
    flat = FlatIndex(metric="cosine", normalize=True)
    flat.build(bundle.corpus_embeddings, bundle.corpus_ids)
    found, _ = flat.search(bundle.query_embeddings, k=10)
    m2_recall, _ = semantic_recall_at_k(bundle.query_ids, found, data.ground_truth)
    enc = load_encoder(root / "checkpoints" / "lstm" / f"seed_{seeds[0]}", device=device)
    m1_recall = evaluate(enc, data, "test", 600)["recall_at_k"]
    report["integration"] = {"member2_flat_recall": m2_recall, "member1_exact_recall": m1_recall}
    if abs(m2_recall - m1_recall) > 0.02:
        raise AssertionError(f"Integration gate failed: Member 2 {m2_recall:.4f} vs Member 1 {m1_recall:.4f}.")

    ev = Evaluator(root=root, config_dir=cdir, device=device, overrides=overrides)
    report["e1"] = word_shuffle.run(ev, list(seeds)).to_dict(orient="records")
    report["e3"] = length_buckets.run(ev, list(seeds)).to_dict(orient="records")
    report["e4"] = pooling_comparison.run(ev, list(seeds)).to_dict(orient="records")
    return report
