"""Member 1 command-line interface (`python -m src.cli <command> --help`)."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

log = logging.getLogger("src.cli")

DEFAULT_VARIANTS = ("bow", "rnn", "lstm", "gru", "transformer", "lstm_last", "lstm_max")
EXPERIMENTS = ("word-shuffle", "length-buckets", "pooling-comparison")


# ---------------------------------------------------------------------------
# Stage functions (also used by the smoke pipeline and tests)
# ---------------------------------------------------------------------------

def prepare_data(cfg: dict[str, Any], root: str | Path = ".") -> dict[str, Any]:
    from src.config import Paths
    from src.data.preprocess import clean_qqp
    from src.data.split import build_splits

    paths = Paths(cfg, root)
    d = cfg["data"]
    if not paths.qqp.exists():
        raise FileNotFoundError(f"QQP file not found at {paths.qqp} (data.qqp_path).")
    clean_qqp(paths.qqp, paths.processed, id_conflict_policy=str(d.get("id_conflict_policy", "error")))
    ratios = tuple(float(r) for r in d.get("supervised_ratios", [0.8, 0.1, 0.1]))
    return build_splits(
        paths.processed, paths.artifacts,
        split_seed=int(d.get("split_seed", 42)), ratios=ratios,
        validation_queries=int(d.get("validation_queries", 1000)), test_queries=int(d.get("test_queries", 1000)),
        subset_sizes=[int(s) for s in d.get("subset_sizes", [10000, 100000, 500000])],
        dev_subset_size=int(d.get("corpus_size", 100000)),
        max_group_fraction=float(d.get("max_group_fraction", 0.05)),
        min_train_pairs=int(d.get("min_train_pairs", 10000)),
        source=str(d.get("source", "qqp")),
    )


def prepare_vocab(cfg: dict[str, Any], root: str | Path = ".") -> dict[str, Any]:
    from src.config import Paths
    from src.data.glove import build_vocab_and_table

    paths = Paths(cfg, root)
    if not paths.glove.exists():
        raise FileNotFoundError(f"GloVe file not found at {paths.glove} (data.glove_path).")
    return build_vocab_and_table(
        paths.processed, paths.artifacts, paths.glove, paths.vocab,
        max_length=int(cfg.get("text", {}).get("max_length", 64)),
        glove_dim=int(cfg.get("encoder", {}).get("word_embedding_dim", 300)),
    )


def evaluate_run(cfg: dict[str, Any], root: str | Path, device: str, split: str, corpus_size: int | None, latency: int) -> dict[str, Any]:
    import numpy as np
    import pandas as pd

    from src.config import Paths, variant_name
    from src.encoders.inference import load_encoder
    from src.evaluation.encoder_eval import EvalData, evaluate, measure_latency
    from src.utils import read_json, write_json

    paths = Paths(cfg, root)
    variant, seed = variant_name(cfg), int(cfg["seed"])
    size = int(corpus_size or cfg["data"].get("corpus_size", 100000))
    ecfg = cfg.get("evaluation", {})
    enc = load_encoder(paths.run_dir(variant, seed), device=device, batch_size=int(ecfg.get("inference_batch_size", 256)), vocab_dir=paths.vocab)
    data = EvalData.load(paths.artifacts, paths.vocab)
    res = evaluate(enc, data, split, size, threads=int(ecfg.get("cpu_threads", 1)), progress=True)
    out_dir = paths.results / "eval" / variant / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "qid": res["query_ids"], "recall_at_10": res["per_query_recall"],
        "retrieved_ids": [json.dumps(r.tolist()) for r in res["retrieved_ids"]],
        "retrieved_scores": [json.dumps([None if not np.isfinite(x) else float(x) for x in r]) for r in res["retrieved_scores"]],
    }).to_json(out_dir / f"{split}_{size}_per_query.jsonl", orient="records", lines=True)
    run_meta = read_json(paths.run_dir(variant, seed) / "run_meta.json")
    summary = {
        "variant": variant, "seed": seed, "checkpoint_id": enc.metadata["checkpoint_id"], "split": split,
        "corpus_size": res["corpus_size"], "n_queries": res["n_queries"], "recall_at_10": res["recall_at_k"],
        "metric": "cosine", "normalization": "L2 copies (exact IndexFlatIP)", "faiss_threads": int(ecfg.get("cpu_threads", 1)),
        "encode_corpus_seconds": res["encode_corpus_seconds"], "encode_queries_seconds": res["encode_queries_seconds"],
        "search_seconds": res["search_seconds"], "corpus_norm_stats": res["corpus_norm_stats"],
        "boundary_ties": res["boundary_ties"], "device": device, "run_status": run_meta.get("status"),
        "train_seconds": run_meta.get("train_seconds"), "parameter_counts": run_meta.get("parameter_counts"),
    }
    if latency > 0:
        qtext = data.queries.set_index("qid")["text"]
        texts = qtext.reindex(res["query_ids"][:latency]).tolist()
        cids = data.corpus_ids(size)
        corpus = enc.encode_token_ids(data.cache.sequences(cids))
        summary["latency"] = measure_latency(enc, texts, corpus, cids, threads=int(ecfg.get("cpu_threads", 1)))
    write_json(out_dir / f"{split}_{size}_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------

def _cfg(args: argparse.Namespace, seed: int | None = None):
    from src.config import load_config

    return load_config(args.config, overrides=args.override, seed=seed if seed is not None else getattr(args, "seed", None))


def cmd_prepare_data(args) -> int:
    m = prepare_data(_cfg(args), args.root)
    print(json.dumps({"counts": m["counts"], "checks": m["checks"]}, indent=2))
    return 0


def cmd_prepare_vocab(args) -> int:
    m = prepare_vocab(_cfg(args), args.root)
    print(json.dumps({k: m[k] for k in ("vocab_size", "train_token_types", "train_token_types_in_glove", "unk_stats_by_split", "truncated_questions")}, indent=2))
    return 0


def cmd_train(args) -> int:
    from src.training.trainer import train_variant

    meta = train_variant(_cfg(args), args.root, device=args.device, replace=args.replace, progress=True)
    print(json.dumps({k: meta.get(k) for k in ("variant", "seed", "status", "stop_reason", "best_validation_recall_at_10", "best_epoch", "train_seconds")}, indent=2))
    return 0 if meta["status"] in ("complete", "budget_limited", "deterministic") else 1


def cmd_evaluate(args) -> int:
    from src.training.trainer import resolve_device

    device = str(resolve_device(args.device))
    s = evaluate_run(_cfg(args), args.root, device, args.split, args.corpus_size, args.latency)
    print(json.dumps({k: s[k] for k in s if k not in ("parameter_counts",)}, indent=2, default=str))
    return 0


def cmd_export(args) -> int:
    from src.export import export_variant
    from src.training.trainer import resolve_device

    device = str(resolve_device(args.device))
    meta = export_variant(_cfg(args), args.root, device=device, corpus_size=args.corpus_size, replace=args.replace, progress=True)
    print(json.dumps({k: meta[k] for k in ("encoder", "seed", "corpus_size", "query_count", "dimension", "checkpoint_id", "spot_check_max_abs_error")}, indent=2))
    return 0


def cmd_validate_export(args) -> int:
    from src.export import validate_export

    print(json.dumps(validate_export(args.path, args.artifacts_dir), indent=2))
    return 0


def cmd_experiment(args) -> int:
    from experiments import length_buckets, pooling_comparison, word_shuffle
    from experiments.common import Evaluator

    ev = Evaluator(root=args.root, config_dir=Path(args.config).parent, device=args.device, split=args.split, overrides=args.override)
    module = {"word-shuffle": word_shuffle, "length-buckets": length_buckets, "pooling-comparison": pooling_comparison}[args.name]
    out = module.run(ev, args.seeds)
    print(out.to_string(index=False))
    return 0


def cmd_smoke(args) -> int:
    from src.smoke import run_smoke

    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="member1_smoke_"))
    try:
        report = run_smoke(work, config_dir=Path(args.config).parent, device=args.device)
        print(json.dumps({k: report[k] for k in ("source", "vocab_size", "runs", "integration")}, indent=2, default=str))
        print(f"[smoke] PASSED (source=synthetic) in {work}")
    finally:
        if not args.work_dir and not args.keep:
            shutil.rmtree(work, ignore_errors=True)
    return 0


def cmd_query(args) -> int:
    from src.end_to_end import main_query
    from src.training.trainer import resolve_device

    if not args.text and args.benchmark <= 0:
        raise SystemExit("error: give --text QUESTION (repeatable) and/or --benchmark N")
    cfg = _cfg(args)
    device = str(resolve_device(args.device))
    summary = main_query(cfg, args.root, device, args.text, args.benchmark, args.corpus_size)
    if args.benchmark > 0:
        from src.config import Paths
        from src.utils import write_json

        out = Paths(cfg, args.root).results / "end_to_end" / f"{summary['variant']}_seed{summary['seed']}_{summary['index']}_{summary['corpus_size']}_{device}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        write_json(out, summary)
        print(f"[query] wrote {out}")
    return 0


def cmd_compare(args) -> int:
    from src.config import load_config
    from src.end_to_end import compare_encoders
    from src.training.trainer import resolve_device

    overrides = [f"search.index={args.index}", *(args.override or [])]
    cfgs = [load_config(c, overrides=overrides, seed=args.seed) for c in args.configs]
    compare_encoders(cfgs, args.root, device=str(resolve_device(args.device)), texts=args.text, qids=args.qid,
                     k=args.k, corpus_size=args.corpus_size)
    return 0


def cmd_info(args) -> int:
    from src.config import Paths, variant_name
    from src.data.glove import load_table
    from src.encoders.factory import build_encoder

    cfg = _cfg(args)
    table = load_table(Paths(cfg, args.root).vocab)
    model = build_encoder(cfg, table)
    print(json.dumps({"variant": variant_name(cfg), "output_dim": model.output_dim, **model.parameter_counts()}, indent=2))
    return 0


def cmd_run_all(args) -> int:
    """Sequential real runs: train every variant x seed, then export and experiments."""
    import torch

    from src.config import Paths, load_config
    from src.export import ExportError, export_variant
    from src.training.trainer import train_variant
    from src.utils import write_json

    base_dir = Path(args.config_dir)
    base = load_config(base_dir / "base.yaml", overrides=args.override)
    paths = Paths(base, args.root)
    problems = []
    for p in (paths.processed / "split_manifest.json", paths.vocab / "embedding_table.npy", paths.vocab / "token_cache.npz"):
        if not p.exists():
            problems.append(f"missing {p} (run prepare-data / prepare-vocab first)")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        problems.append("CUDA requested but not available")
    free_gb = shutil.disk_usage(Path(args.root).resolve()).free / 1e9
    if args.export_size:
        need = len(args.variants) * len(args.seeds) * args.export_size * 300 * 4 / 1e9
        if need > free_gb * 0.9:
            problems.append(f"exports need ~{need:.1f} GB but only {free_gb:.1f} GB free")
    if problems:
        for p in problems:
            print(f"[run-all] precheck failed: {p}", file=sys.stderr)
        return 2
    log_rows = []
    for variant in args.variants:
        for seed in args.seeds:
            cfg = load_config(base_dir / f"{variant}.yaml", overrides=args.override, seed=seed)
            row = {"variant": variant, "seed": seed, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
            try:
                meta = train_variant(cfg, args.root, device=args.device, replace=args.replace, progress=True)
                row.update(status=meta["status"], val_recall=meta.get("best_validation_recall_at_10"), train_seconds=meta.get("train_seconds"))
                if args.export_size:
                    try:
                        export_variant(cfg, args.root, device=args.device, corpus_size=args.export_size, replace=args.replace)
                        row["export"] = "ok"
                    except ExportError as exc:
                        row["export"] = f"skipped: {exc}"
            except Exception as exc:  # log and continue with the next run
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc(limit=5))
            log_rows.append(row)
            print(f"[run-all] {variant} seed {seed}: {row.get('status')} val={row.get('val_recall')} export={row.get('export')}")
            write_json(paths.results / "run_all_log.json", log_rows)
    if not args.skip_experiments:
        from experiments import length_buckets, pooling_comparison, word_shuffle
        from experiments.common import Evaluator

        ev = Evaluator(root=args.root, config_dir=base_dir, device=args.device, split="test", overrides=args.override)
        for module in (word_shuffle, length_buckets, pooling_comparison):
            module.run(ev, args.seeds)
    failed = [r for r in log_rows if r.get("status") == "failed"]
    return 1 if failed else 0


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.cli", description="Member 1: data, encoders, training, evaluation, export, experiments.")
    p.add_argument("--root", default=".", help="Project root that relative config paths resolve against.")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, seed=False, device=False):
        sp.add_argument("--config", default="configs/base.yaml", help="Variant or base YAML (inherits base.yaml).")
        sp.add_argument("--override", action="append", default=[], help="Dotted override key.path=value (repeatable).")
        if seed:
            sp.add_argument("--seed", type=int, default=None, help="Experimental seed (overrides config seed).")
        if device:
            sp.add_argument("--device", default="auto", help="cpu | cuda | auto")

    sp = sub.add_parser("prepare-data", help="Clean QQP, build splits, queries, ground truth, subsets.")
    common(sp); sp.set_defaults(func=cmd_prepare_data)
    sp = sub.add_parser("prepare-vocab", help="Train-only vocabulary, frozen GloVe table, token cache.")
    common(sp); sp.set_defaults(func=cmd_prepare_vocab)
    sp = sub.add_parser("train", help="Train one variant/seed (BoW: deterministic reference).")
    common(sp, seed=True, device=True)
    sp.add_argument("--replace", action="store_true", help="Discard existing checkpoints for this run.")
    sp.set_defaults(func=cmd_train)
    sp = sub.add_parser("evaluate", help="Exact cosine semantic Recall@10 for a trained run.")
    common(sp, seed=True, device=True)
    sp.add_argument("--split", choices=("validation", "test"), default="validation")
    sp.add_argument("--corpus-size", type=int, default=None)
    sp.add_argument("--latency", type=int, default=0, help="Also time N single-query encodes/searches.")
    sp.set_defaults(func=cmd_evaluate)
    sp = sub.add_parser("export", help="Export raw corpus/query embeddings for Member 2.")
    common(sp, seed=True, device=True)
    sp.add_argument("--corpus-size", type=int, default=None)
    sp.add_argument("--replace", action="store_true")
    sp.set_defaults(func=cmd_export)
    sp = sub.add_parser("validate-export", help="Validate an export directory against the shared contract.")
    sp.add_argument("--path", required=True)
    sp.add_argument("--artifacts-dir", default="artifacts")
    sp.set_defaults(func=cmd_validate_export)
    sp = sub.add_parser("experiment", help="Run E1/E3/E4 on frozen checkpoints (no retraining).")
    common(sp, device=True)
    sp.add_argument("--name", choices=EXPERIMENTS, required=True)
    sp.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    sp.add_argument("--split", choices=("validation", "test"), default="test")
    sp.set_defaults(func=cmd_experiment)
    sp = sub.add_parser("smoke", help="End-to-end CPU smoke run on a synthetic fixture.")
    sp.add_argument("--config", default="configs/base.yaml")
    sp.add_argument("--device", default="cpu")
    sp.add_argument("--work-dir", default=None)
    sp.add_argument("--keep", action="store_true", help="Keep the temporary smoke directory.")
    sp.set_defaults(func=cmd_smoke)
    sp = sub.add_parser("query", help="End-to-end search: encode typed text + Member 2 index (with latency).")
    common(sp, seed=True)
    sp.add_argument("--device", default="cpu", help="cpu (default, demo setting) | cuda | auto")
    sp.add_argument("--text", action="append", default=[], help="Question to search (repeatable).")
    sp.add_argument("--benchmark", type=int, default=0, help="Time N test queries end to end (encode + search).")
    sp.add_argument("--corpus-size", type=int, default=None, help="10000 | 100000 | 500000 (needs that export).")
    sp.set_defaults(func=cmd_query)
    sp = sub.add_parser("compare", help="Live demo: one question, top-k from two (or more) encoders side by side.")
    sp.add_argument("--configs", nargs="+", required=True, help="Variant configs, e.g. configs/lstm.yaml configs/bow.yaml")
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--override", action="append", default=[], help="Extra key=value applied to every config.")
    sp.add_argument("--index", default="flat", help="Same index for all encoders (default flat = exact, isolates the encoder).")
    sp.add_argument("--device", default="cpu")
    sp.add_argument("--text", action="append", default=[], help="Question to search (repeatable).")
    sp.add_argument("--qid", type=int, action="append", default=[], help="A validation/test query ID; marks its labelled duplicates with *.")
    sp.add_argument("-k", type=int, default=5)
    sp.add_argument("--corpus-size", type=int, default=None)
    sp.set_defaults(func=cmd_compare)
    sp = sub.add_parser("info", help="Parameter counts for a variant config.")
    common(sp); sp.set_defaults(func=cmd_info)
    sp = sub.add_parser("run-all", help="Sequentially train/export all variants and seeds, then experiments.")
    sp.add_argument("--config-dir", default="configs")
    sp.add_argument("--override", action="append", default=[])
    sp.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    sp.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    sp.add_argument("--device", default="cuda")
    sp.add_argument("--export-size", type=int, default=0, help="Export corpus size after training (0 = no export).")
    sp.add_argument("--replace", action="store_true", help="Retrain/re-export even if finished runs exist.")
    sp.add_argument("--skip-experiments", action="store_true")
    sp.set_defaults(func=cmd_run_all)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    logging.getLogger("faiss").setLevel(logging.WARNING)
    try:
        return int(args.func(args) or 0)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        if args.verbose:
            traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
