"""Contract tests: no NLP/PyTorch imports, artifact loader layout, provenance, and benchmark CSV."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from search.benchmark import BENCHMARK_CSV_COLUMNS, run_benchmark_from_config
from search.generate_mock import generate_mock_dataset
from search.loader import load_artifacts

PROHIBITED_IMPORTS: set[str] = {
    "torch",
    "transformers",
    "tensorflow",
    "keras",
    "jax",
    "spacy",
    "nltk",
    "gensim",
    "sentence_transformers",
}


def test_no_prohibited_ml_or_nlp_imports_anywhere_in_search_package() -> None:
    """Enforce rule: search module operates strictly on NumPy, FAISS-CPU, and standard stack."""
    search_root = Path(__file__).resolve().parents[1]
    for py_file in search_root.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_pkg = alias.name.split(".")[0]
                    assert top_pkg not in PROHIBITED_IMPORTS, (
                        f"Prohibited import {top_pkg!r} found in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_pkg = node.module.split(".")[0]
                assert top_pkg not in PROHIBITED_IMPORTS, (
                    f"Prohibited import {top_pkg!r} found in {py_file}"
                )


def test_mock_generator_and_loader_override_support_256d_and_300d(tmp_path: Path) -> None:
    """Verify `--artifacts-dir` mock round-trip for 256-d neural and 300-d GloVe shapes."""
    for dim, mode in ((256, "clustered"), (300, "random")):
        mock_dir = tmp_path / f"mock_{mode}_{dim}"
        generate_mock_dataset(out_dir=mock_dir, mode=mode, n=200, d=dim, q=25, seed=42)

        bundle = load_artifacts(artifacts_dir=mock_dir)
        assert bundle.corpus_embeddings.shape == (200, dim)
        assert bundle.query_embeddings.shape == (25, dim)
        assert bundle.corpus_embeddings.dtype == np.float32
        assert bundle.corpus_ids.dtype == np.int64
        # Verify non-contiguous ID formula 1000 + 2 * arange(n)
        np.testing.assert_array_equal(
            bundle.corpus_ids[:4], np.array([1000, 1002, 1004, 1006], dtype=np.int64)
        )
        assert bundle.ground_truth is not None
        assert len(bundle.ground_truth) == 25


def test_real_shared_artifact_layout_subsets_alignment_and_provenance(
    tmp_path: Path,
) -> None:
    """Verify full shared `artifacts/` layout, subset slicing, alignment, and E6 provenance guard."""
    artifacts_root = tmp_path / "artifacts"
    rng = np.random.default_rng(42)

    # Create corpus.csv, queries.csv, ground_truth.json (string keys -> list of ints), and subsets
    artifacts_root.mkdir(parents=True)
    corpus_ids = np.array([100 + 10 * i for i in range(50)], dtype=np.int64)
    query_ids = np.array([9001, 9002, 9003, 9004], dtype=np.int64)

    pd.DataFrame({"qid": corpus_ids, "text": [f"Question {i}" for i in corpus_ids]}).to_csv(
        artifacts_root / "corpus.csv", index=False
    )
    pd.DataFrame(
        {
            "qid": query_ids,
            "text": ["Q1", "Q2", "Q3", "Q4"],
            "split": ["val", "val", "test", "test"],
        }
    ).to_csv(artifacts_root / "queries.csv", index=False)

    with (artifacts_root / "ground_truth.json").open("w", encoding="utf-8") as fh:
        json.dump({"9001": [100, 120], "9003": [150]}, fh)

    subsets_dir = artifacts_root / "subsets"
    subsets_dir.mkdir()
    subset_20 = corpus_ids[::2][:20].copy()
    np.save(subsets_dir / "corpus_20.npy", subset_20, allow_pickle=False)

    # Populate two encoders (transformer & gru) under embeddings/<encoder>/seed_42/
    for enc in ("transformer", "gru"):
        enc_dir = artifacts_root / "embeddings" / enc / "seed_42"
        enc_dir.mkdir(parents=True)
        c_emb = rng.standard_normal((50, 64)).astype(np.float32)
        q_emb = rng.standard_normal((4, 64)).astype(np.float32)
        np.save(enc_dir / "corpus_embeddings.npy", c_emb, allow_pickle=False)
        np.save(enc_dir / "corpus_ids.npy", corpus_ids, allow_pickle=False)
        np.save(enc_dir / "query_embeddings.npy", q_emb, allow_pickle=False)
        np.save(enc_dir / "query_ids.npy", query_ids, allow_pickle=False)
        with (enc_dir / "metadata.json").open("w", encoding="utf-8") as fh:
            json.dump(
                {"encoder": enc, "checkpoint": f"{enc}-best.pt", "seed": 42, "output_dim": 64},
                fh,
            )

    # 1. Matched space + subset_20 + ground_truth int-key conversion + split filter
    bundle = load_artifacts(
        artifacts_root=artifacts_root,
        encoder="transformer",
        seed=42,
        corpus_size=20,
        load_text_csvs=True,
        split="test",
    )
    assert bundle.corpus_embeddings.shape == (20, 64)
    np.testing.assert_array_equal(bundle.corpus_ids, subset_20)
    np.testing.assert_array_equal(bundle.query_ids, np.array([9003, 9004], dtype=np.int64))
    assert bundle.ground_truth == {9001: [100, 120], 9003: [150]}

    # 2. Provenance mismatch rejected by default, accepted ONLY with allow_incompatible_space=True
    with pytest.raises(ValueError, match="Incompatible embedding space"):
        load_artifacts(
            artifacts_root=artifacts_root,
            encoder="transformer",
            query_encoder="gru",
            seed=42,
            allow_incompatible_space=False,
        )

    cross_bundle = load_artifacts(
        artifacts_root=artifacts_root,
        encoder="transformer",
        query_encoder="gru",
        seed=42,
        allow_incompatible_space=True,
    )
    assert cross_bundle.encoder == "transformer"
    assert cross_bundle.query_encoder == "gru"

    # 3. Duplicate IDs and misaligned rows must be rejected
    bad_dir = tmp_path / "bad_bundle"
    bad_dir.mkdir()
    np.save(bad_dir / "corpus_embeddings.npy", np.ones((3, 8), dtype=np.float32), allow_pickle=False)
    np.save(bad_dir / "corpus_ids.npy", np.array([10, 10, 20], dtype=np.int64), allow_pickle=False)
    np.save(bad_dir / "query_embeddings.npy", np.ones((2, 8), dtype=np.float32), allow_pickle=False)
    np.save(bad_dir / "query_ids.npy", np.array([1, 2], dtype=np.int64), allow_pickle=False)
    (bad_dir / "metadata.json").write_text(json.dumps({"encoder": "mock"}), encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate"):
        load_artifacts(artifacts_dir=bad_dir)

    # Misaligned row count (3 embeddings vs 2 IDs)
    np.save(bad_dir / "corpus_ids.npy", np.array([10, 20], dtype=np.int64), allow_pickle=False)
    with pytest.raises(ValueError, match="Row alignment mismatch"):
        load_artifacts(artifacts_dir=bad_dir)


def test_benchmark_csv_export_schema_exact_columns(tmp_path: Path) -> None:
    """Benchmark runner must export the exact 19 required CSV columns with valid metrics."""
    mock_dir = tmp_path / "mock_bench"
    generate_mock_dataset(out_dir=mock_dir, mode="clustered", n=300, d=64, q=15, seed=42)
    csv_out = tmp_path / "bench.csv"

    row = run_benchmark_from_config(
        config_path="configs/default.yaml",
        artifacts_dir=mock_dir,
        overrides=["evaluation.warmup_queries=10", "evaluation.repetitions=2"],
        out_csv=csv_out,
    )
    df = pd.read_csv(csv_out)
    assert list(df.columns) == BENCHMARK_CSV_COLUMNS
    assert len(df) == 1
    assert row["mean_ms"] > 0.0
    assert row["index_bytes"] > 0
    assert row["peak_rss_bytes"] > 0
    assert 0.0 <= row["ann_recall_at_10"] <= 1.0


def test_experiment_runners_and_live_swap_smoke(tmp_path: Path) -> None:
    """Smoke-test E2, E5, E6, E7 runners + plot outputs and live-swap CLI workflow."""
    from search.experiments import (
        run_experiment_e2,
        run_experiment_e5,
        run_experiment_e6,
        run_experiment_e7,
        run_live_swap,
    )
    from search.factory import load_config
    import yaml

    fast_cfg = load_config(
        "configs/default.yaml",
        overrides=[
            "data.corpus_size=120",
            "evaluation.warmup_queries=5",
            "evaluation.repetitions=1",
            "search.ivf.nlist=8",
            "search.hnsw.M=8",
            "search.hnsw.ef_construction=32",
        ],
    )
    cfg_file = tmp_path / "fast.yaml"
    cfg_file.write_text(yaml.safe_dump(fast_cfg), encoding="utf-8")

    # Build two mini encoder spaces (transformer & gru) so E6 also runs end-to-end
    art_root = tmp_path / "artifacts"
    generate_mock_dataset(
        out_dir=art_root / "embeddings" / "transformer" / "seed_42",
        mode="clustered",
        n=120,
        d=32,
        q=10,
        seed=42,
        encoder_name="transformer",
    )
    generate_mock_dataset(
        out_dir=art_root / "embeddings" / "gru" / "seed_42",
        mode="random",
        n=120,
        d=32,
        q=10,
        seed=99,
        encoder_name="gru",
    )
    fast_cfg["data"]["artifacts_root"] = str(art_root)
    fast_cfg["encoder"]["type"] = "transformer"
    cfg_file.write_text(yaml.safe_dump(fast_cfg), encoding="utf-8")

    _, e2_sum = run_experiment_e2(cfg_file, out_dir=tmp_path / "e2", seeds=[42])
    assert len(e2_sum) == 6
    assert (tmp_path / "e2" / "e2_metrics_comparison.png").exists()

    _, e5_ratios = run_experiment_e5(
        cfg_file, out_dir=tmp_path / "e5", sizes=[40, 120], seeds=[42]
    )
    assert len(e5_ratios) == 2
    assert (tmp_path / "e5" / "e5_scaling.png").exists()

    e6_df = run_experiment_e6(
        cfg_file,
        corpus_encoder="transformer",
        incompatible_query_encoder="gru",
        out_dir=tmp_path / "e6",
        seeds=[42],
    )
    # Matched + incompatible conditions on exact Flat and on the configured HNSW.
    assert len(e6_df) == 4
    assert set(e6_df["index"]) == {"flat", "hnsw"}
    assert bool(e6_df["provenance_guard_rejected_without_flag"].all())
    assert (tmp_path / "e6" / "e6_incompatible_spaces.png").exists()

    _, e7_sum = run_experiment_e7(
        cfg_file, encoders=["transformer"], out_dir=tmp_path / "e7", seeds=[42]
    )
    # 1 Flat + 9 LSH + 6 IVF + 5 HNSW = 21 configurations
    assert len(e7_sum) == 21
    assert (tmp_path / "e7" / "e7_ann_recall_vs_latency.png").exists()

    demo = run_live_swap(
        cfg_file, overrides=["search.index=ivf", "search.ivf.nprobe=4"], query_row=0
    )
    assert demo["top_ids"].shape == (10,)
    assert demo["query_ms"] > 0.0
