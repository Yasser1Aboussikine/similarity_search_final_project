"""Export contract, Member 2 compatibility, E1/E3/E4 helpers, config and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.common import bucket_of, shuffle_permutation, shuffled_sequences
from src.config import load_config, variant_name

ROOT = Path(__file__).resolve().parent.parent


def test_export_contract_no_overwrite_and_member2_loader(trained_env, variant_cfg):
    from search.loader import load_artifacts
    from src.export import EXPORT_FILES, ExportError, export_variant, validate_export

    root = trained_env["root"]
    cfg = variant_cfg("lstm")
    meta = export_variant(cfg, root, device="cpu", corpus_size=600)
    d = root / "artifacts" / "embeddings" / "lstm" / "seed_42"
    assert all((d / f).exists() for f in EXPORT_FILES)
    c = np.load(d / "corpus_embeddings.npy")
    assert c.dtype == np.float32 and c.flags["C_CONTIGUOUS"] and c.shape == (600, 256)
    assert np.array_equal(np.load(d / "corpus_ids.npy"), np.load(root / "artifacts" / "subsets" / "corpus_600.npy"))
    assert np.load(d / "query_ids.npy").shape == (40,)                                  # validation + test
    assert meta["normalized"] is False and meta["source"] == "synthetic"
    assert np.all(np.linalg.norm(c, axis=1) > 1e-12)
    validate_export(d, root / "artifacts")
    with pytest.raises(ExportError, match="already exists"):
        export_variant(cfg, root, device="cpu", corpus_size=600)
    bundle = load_artifacts(artifacts_root=root / "artifacts", encoder="lstm", seed=42, corpus_size=200, split="test")
    assert bundle.corpus_embeddings.shape == (200, 256) and bundle.query_ids.shape == (20,)
    # Corrupt a file -> validation fails on checksum.
    arr = np.load(d / "query_embeddings.npy"); arr[0, 0] += 1.0; np.save(d / "query_embeddings.npy", arr)
    with pytest.raises(ExportError, match="checksum"):
        validate_export(d)
    export_variant(cfg, root, device="cpu", corpus_size=600, replace=True)
    validate_export(d, root / "artifacts")


def test_bow_deterministic_seeds_reuse_arrays(trained_env, variant_cfg):
    from src.export import export_variant
    from src.training.trainer import train_variant

    root = trained_env["root"]
    export_variant(variant_cfg("bow"), root, device="cpu", corpus_size=600)
    train_variant(variant_cfg("bow", seed=43), root, device="cpu")
    meta = export_variant(variant_cfg("bow", seed=43), root, device="cpu", corpus_size=600)
    a = np.load(root / "artifacts" / "embeddings" / "bow" / "seed_42" / "corpus_embeddings.npy")
    b = np.load(root / "artifacts" / "embeddings" / "bow" / "seed_43" / "corpus_embeddings.npy")
    np.testing.assert_array_equal(a, b)
    assert meta["deterministic_copy_of"] == "seed_42" and meta["seed"] == 43


def test_shuffle_permutations_fixed_and_bow_invariant(trained_env):
    from src.encoders.inference import load_encoder
    from src.evaluation.encoder_eval import EvalData

    p1 = shuffle_permutation(123456789012, 10)
    assert np.array_equal(p1, shuffle_permutation(123456789012, 10))
    assert not np.array_equal(p1, shuffle_permutation(123456789013, 10))
    seqs, unchanged = shuffled_sequences([np.array([5]), np.array([4, 4, 4]), np.array([1, 2, 3, 4, 5, 6])], np.array([1, 2, 3]))
    assert unchanged.tolist()[:2] == [True, True] and sorted(seqs[2].tolist()) == [1, 2, 3, 4, 5, 6]
    root = trained_env["root"]
    data = EvalData.load(root / "artifacts", root / "processed" / "vocab")
    qids = data.query_ids("test")
    enc = load_encoder(root / "checkpoints" / "bow" / "seed_42")
    orig = enc.encode_token_ids(data.cache.sequences(qids))
    shuf = enc.encode_token_ids(shuffled_sequences(data.cache.sequences(qids), qids)[0])
    np.testing.assert_allclose(orig, shuf, atol=1e-5)


def test_length_bucket_boundaries():
    assert [bucket_of(n) for n in (1, 8, 9, 16, 17, 32, 33, 300)] == ["1-8", "1-8", "9-16", "9-16", "17-32", "17-32", "33+", "33+"]
    with pytest.raises(ValueError):
        bucket_of(0)


def test_config_inheritance_and_variant_paths():
    lstm = load_config(ROOT / "configs" / "lstm.yaml")
    last = load_config(ROOT / "configs" / "lstm_last.yaml", seed=43)
    assert lstm["training"]["learning_rate"] == 0.001 and lstm["search"]["index"] == "hnsw"
    assert variant_name(lstm) == "lstm" and variant_name(last) == "lstm_last" and last["seed"] == 43
    assert variant_name(load_config(ROOT / "configs" / "gru.yaml", overrides=["encoder.pooling=max"])) == "gru_max"
    assert "output_dim" not in lstm["encoder"]


def test_cli_help_and_invalid_config():
    ok = subprocess.run([sys.executable, "-m", "src.cli", "--help"], cwd=ROOT, capture_output=True, text=True)
    assert ok.returncode == 0 and "prepare-data" in ok.stdout
    bad = subprocess.run([sys.executable, "-m", "src.cli", "info", "--config", "configs/does_not_exist.yaml"], cwd=ROOT, capture_output=True, text=True)
    assert bad.returncode != 0 and "error" in bad.stderr


def test_full_smoke_pipeline(tmp_path):
    from src.smoke import run_smoke

    report = run_smoke(tmp_path, config_dir=ROOT / "configs", device="cpu", seeds=(42, 43))
    assert report["source"] == "synthetic"
    assert all(r["status"] in ("complete", "budget_limited", "deterministic") for r in report["runs"].values())
    assert abs(report["integration"]["member2_flat_recall"] - report["integration"]["member1_exact_recall"]) <= 0.02
    e1 = {r["variant"]: r for r in report["e1"]}
    assert e1["bow"]["mean_drop_pp"] == pytest.approx(0.0, abs=1e-9)
    assert (tmp_path / "results" / "e3_length_buckets" / "e3_length_buckets.png").exists()
    assert (tmp_path / "results" / "e4_pooling" / "paired_differences.csv").exists()


def test_end_to_end_query_and_checkpoint_guard(trained_env, variant_cfg, capsys):
    import json as _json

    from src.end_to_end import IncompatibleIndexError, main_query
    from src.export import export_variant

    root = trained_env["root"]
    cfg = variant_cfg("lstm", extra=["search.index=hnsw"])
    export_variant(cfg, root, device="cpu", corpus_size=600, replace=True)
    summary = main_query(cfg, root, "cpu", ["what is w1 ?"], n_benchmark=10, corpus_size=600)
    out = capsys.readouterr().out
    assert "Q: what is w1 ?" in out and "end-to-end" in out
    bench = summary["benchmark"]
    assert bench["n_queries"] == 10 and 0.0 <= bench["recall_at_10"] <= 1.0
    assert bench["end_to_end_p50_ms"] >= bench["search_p50_ms"] > 0
    # Corpus vectors from another checkpoint must be refused, not searched silently.
    meta_path = root / "artifacts" / "embeddings" / "lstm" / "seed_42" / "metadata.json"
    meta = _json.loads(meta_path.read_text())
    meta["checkpoint_id"] = meta["checkpoint"] = "sha256:other"
    meta_path.write_text(_json.dumps(meta))
    with pytest.raises(IncompatibleIndexError, match="Re-export"):
        main_query(cfg, root, "cpu", ["what is w1 ?"], n_benchmark=0, corpus_size=600)
    export_variant(cfg, root, device="cpu", corpus_size=600, replace=True)


def test_compare_side_by_side(trained_env, variant_cfg, capsys):
    import json as _json

    from src.end_to_end import compare_encoders
    from src.export import export_variant

    root = trained_env["root"]
    cfgs = [variant_cfg(v, extra=["search.index=flat"]) for v in ("lstm", "bow")]
    for c in cfgs:
        export_variant(c, root, device="cpu", corpus_size=600, replace=True)
    qid = int(next(iter(_json.loads((root / "artifacts" / "ground_truth.json").read_text()))))
    out = compare_encoders(cfgs, root, texts=["what is w1 ?"], qids=[qid], k=5, corpus_size=600)
    printed = capsys.readouterr().out
    assert len(out) == 2 and all(len(r["results"]) == 2 for r in out)
    assert "lstm (seed 42, flat)" in printed and "bow (seed 42, flat)" in printed
    assert "hits in top 5:" in printed and "labelled duplicates in the corpus" in printed


def test_significance_on_saved_per_query(tmp_path):
    import json as _json

    from experiments.significance import main

    rng = np.random.default_rng(0)
    for v, base in (("lstm", 0.8), ("bow", 0.6)):
        for s in (42, 43, 44):
            d = tmp_path / "results/member1/per_query" / v / f"seed_{s}"
            d.mkdir(parents=True)
            with (d / "original_test_100000.jsonl").open("w") as fh:
                for q in range(300):
                    fh.write(_json.dumps({"query_id": q, "recall_at_10": float(rng.random() < base)}) + "\n")
    main(["--root", str(tmp_path), "--n-boot", "500"])
    pairs = pd.read_csv(tmp_path / "results/member1/significance/paired_differences.csv")
    row = pairs.iloc[0]
    assert (row["better"], row["worse"]) == ("lstm", "bow") and bool(row["significant_at_5pct"])
