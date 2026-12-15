"""Regression tests for the post-review fixes to the search package."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import pytest

from search.benchmark import BENCHMARK_CSV_COLUMNS, benchmark_bundle, measure_query_latency
from search.evaluation import format_mean_std, summarize_seed_values
from search.factory import (
    build_index_from_config,
    canonical_split,
    config_for_seed,
    load_config,
    resolve_split,
    variant_name,
)
from search.flat import FlatIndex
from search.generate_mock import generate_mock_dataset
from search.loader import load_artifacts
from search.lsh import LSHIndex
from search.metrics import exact_score_matrix

ROOT = Path(__file__).resolve().parents[2]


def _real_layout(tmp_path: Path, source: str = "qqp", with_subset: bool = True, meta_extra: dict | None = None) -> Path:
    """Minimal Member 1-style artifacts tree: 30 corpus rows, 4 queries (2 validation, 2 test)."""
    root = tmp_path / "artifacts"
    rng = np.random.default_rng(0)
    corpus_ids = np.arange(100, 130, dtype=np.int64)
    query_ids = np.array([900, 901, 902, 903], dtype=np.int64)
    root.mkdir(parents=True)
    pd.DataFrame({"qid": query_ids, "text": list("abcd"), "split": ["validation", "validation", "test", "test"]}).to_csv(
        root / "queries.csv", index=False
    )
    (root / "ground_truth.json").write_text(json.dumps({str(q): [int(corpus_ids[i])] for i, q in enumerate(query_ids)}))
    if with_subset:
        (root / "subsets").mkdir()
        np.save(root / "subsets" / "corpus_20.npy", corpus_ids[:20])
    for enc in ("lstm", "lstm_last"):
        d = root / "embeddings" / enc / "seed_42"
        d.mkdir(parents=True)
        np.save(d / "corpus_embeddings.npy", rng.standard_normal((30, 16)).astype(np.float32))
        np.save(d / "corpus_ids.npy", corpus_ids)
        np.save(d / "query_embeddings.npy", rng.standard_normal((4, 16)).astype(np.float32))
        np.save(d / "query_ids.npy", query_ids)
        meta = {"source": source, "encoder": enc, "seed": 42, "dimension": 16, "normalized": False, "checkpoint_id": f"sha256:{enc}"}
        meta.update(meta_extra or {})
        (d / "metadata.json").write_text(json.dumps(meta))
    return root


# --- split selection ---------------------------------------------------------

def test_split_selection_and_aliases(tmp_path: Path) -> None:
    root = _real_layout(tmp_path)
    test = load_artifacts(artifacts_root=root, encoder="lstm", seed=42, split="test")
    val = load_artifacts(artifacts_root=root, encoder="lstm", seed=42, split="val")
    assert test.query_ids.tolist() == [902, 903] and test.query_split == "test"
    assert val.query_ids.tolist() == [900, 901] and val.query_split == "validation"
    assert load_artifacts(artifacts_root=root, encoder="lstm", seed=42).query_split is None
    assert canonical_split("all") is None and canonical_split("VAL") == "validation"
    with pytest.raises(ValueError):
        canonical_split("train")
    assert resolve_split({}) == "test"
    assert resolve_split({"evaluation": {"split": "validation"}}, "all") is None


def test_real_split_requires_queries_csv(tmp_path: Path) -> None:
    root = _real_layout(tmp_path)
    (root / "queries.csv").unlink()
    with pytest.raises(FileNotFoundError, match="queries.csv"):
        load_artifacts(artifacts_root=root, encoder="lstm", seed=42, split="test")


# --- subsets, metadata, variants -----------------------------------------------

def test_real_exports_never_fall_back_to_prefix(tmp_path: Path) -> None:
    root = _real_layout(tmp_path, with_subset=False)
    with pytest.raises(FileNotFoundError, match="Subset manifest"):
        load_artifacts(artifacts_root=root, encoder="lstm", seed=42, corpus_size=20)
    mock_root = _real_layout(tmp_path / "m", source="mock", with_subset=False)
    assert load_artifacts(artifacts_root=mock_root, encoder="lstm", seed=42, corpus_size=20).corpus_ids.shape == (20,)


@pytest.mark.parametrize(
    "extra, match",
    [({"dimension": 32}, "dimension"), ({"seed": 43}, "seed 43"), ({"normalized": True}, "normalized=true")],
)
def test_metadata_validated_against_arrays(tmp_path: Path, extra: dict, match: str) -> None:
    root = _real_layout(tmp_path, meta_extra=extra)
    with pytest.raises(ValueError, match=match):
        load_artifacts(artifacts_root=root, encoder="lstm", seed=42)


def test_real_metadata_requires_contract_keys(tmp_path: Path) -> None:
    root = _real_layout(tmp_path)
    meta_path = root / "embeddings" / "lstm" / "seed_42" / "metadata.json"
    meta = json.loads(meta_path.read_text())
    del meta["checkpoint_id"]
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="missing required key"):
        load_artifacts(artifacts_root=root, encoder="lstm", seed=42)


def test_variant_name_uses_pooling() -> None:
    assert variant_name({"encoder": {"type": "lstm", "pooling": "mean"}}) == "lstm"
    assert variant_name({"encoder": {"type": "lstm", "pooling": "last"}}) == "lstm_last"
    assert variant_name({"encoder": {"type": "lstm_last", "pooling": "last"}}) == "lstm_last"
    assert variant_name({"encoder": {"type": "gru"}}) == "gru"


def test_config_inheritance_matches_member1_variants() -> None:
    cfg = load_config(ROOT / "configs" / "lstm_last.yaml", overrides=["search.index=ivf"])
    assert variant_name(cfg) == "lstm_last"
    assert cfg["search"]["index"] == "ivf" and cfg["search"]["hnsw"]["M"] == 32  # inherited from base.yaml
    assert "inherit" not in cfg


# --- seeds, std, threads, RSS ----------------------------------------------------

def test_index_randomness_follows_embedding_seed() -> None:
    x = np.random.default_rng(1).standard_normal((50, 8)).astype(np.float32)
    ids = np.arange(50, dtype=np.int64)
    base = {"seed": 42, "search": {"index": "lsh", "lsh": {"n_bits": 6, "n_tables": 2}}}
    planes = []
    for s in (42, 43):
        idx = build_index_from_config(config_for_seed(base, s))
        idx.build(x, ids)
        planes.append(idx._hyperplanes)
    assert not np.array_equal(planes[0], planes[1])
    explicit = {"seed": 42, "search": {"index": "lsh", "lsh": {"n_bits": 6, "n_tables": 2, "seed": 7}}}
    assert build_index_from_config(config_for_seed(explicit, 43)).seed == 7


def test_single_seed_std_is_undefined() -> None:
    stats = summarize_seed_values([0.8])
    assert stats["mean"] == 0.8 and np.isnan(stats["std"])
    assert "std undefined" in format_mean_std([0.8])


def test_latency_pins_and_restores_faiss_threads() -> None:
    x = np.random.default_rng(2).standard_normal((200, 16)).astype(np.float32)
    idx = FlatIndex()
    idx.build(x, np.arange(200, dtype=np.int64))
    before = faiss.omp_get_max_threads()
    seen: list[int] = []
    original = idx.search

    def spy(*a, **k):
        seen.append(faiss.omp_get_max_threads())
        return original(*a, **k)

    idx.search = spy  # type: ignore[method-assign]
    measure_query_latency(idx, x[:5], top_k=3, warmup_queries=2, repetitions=1, threads=1)
    assert set(seen) == {1}
    assert faiss.omp_get_max_threads() == before


def test_benchmark_row_reports_split_exclusions_threads(tmp_path: Path) -> None:
    root = _real_layout(tmp_path)
    gt_path = root / "ground_truth.json"
    gt = json.loads(gt_path.read_text())
    gt["903"] = []  # one test query without relevant items -> excluded, and counted
    gt_path.write_text(json.dumps(gt))
    bundle = load_artifacts(artifacts_root=root, encoder="lstm", seed=42, split="test")
    cfg = {"search": {"index": "flat", "metric": "cosine", "top_k": 10}, "evaluation": {"warmup_queries": 1, "repetitions": 1, "cpu_threads": 1}}
    row, _, _ = benchmark_bundle(bundle, cfg)
    assert list(row)[: len(BENCHMARK_CSV_COLUMNS)] == BENCHMARK_CSV_COLUMNS[: len(row)]
    assert row["query_split"] == "test" and row["evaluated_queries"] == 1 and row["excluded_queries"] == 1
    assert row["search_threads"] == 1 and row["peak_rss_bytes"] > 0 and np.isnan(row["lsh_avg_candidates"])


# --- mock geometry, exact reference, LSH build -------------------------------------

def test_mock_clusters_and_planted_neighbors_are_meaningful(tmp_path: Path) -> None:
    generate_mock_dataset(tmp_path, mode="clustered", n=2000, d=256, q=50, seed=3)
    c = np.load(tmp_path / "corpus_embeddings.npy")
    q = np.load(tmp_path / "query_embeddings.npy")
    ids = np.load(tmp_path / "corpus_ids.npy")
    planted = np.load(tmp_path / "planted_neighbor_ids.npy")
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    sims = q @ c.T
    top = -np.sort(-sims, axis=1)
    assert np.all(ids[sims.argmax(1)] == planted)       # planted neighbour is the nearest
    assert top[:, 0].mean() > 0.9                         # query ~ planted (noise norm 0.3)
    assert 0.5 < top[:, 1].mean() < 0.9                   # cluster mates clearly related
    assert abs(np.median(sims)) < 0.1                     # other clusters ~ orthogonal


def test_exact_euclidean_reference_tiled_matches_direct() -> None:
    rng = np.random.default_rng(4)
    q = rng.standard_normal((7, 5)).astype(np.float32)
    c = rng.standard_normal((13, 5)).astype(np.float32)
    direct = ((q[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    np.testing.assert_allclose(exact_score_matrix(q, c, metric="euclidean", normalize=False, chunk_size=3), direct, rtol=1e-5)


def test_lsh_vectorised_build_buckets_match_signatures() -> None:
    x = np.random.default_rng(5).standard_normal((500, 12)).astype(np.float32)
    lsh = LSHIndex(n_bits=4, n_tables=3, seed=1, build_batch_size=128)
    lsh.build(x, np.arange(500, dtype=np.int64) * 3)
    keys = lsh.compute_signatures(lsh._corpus_vecs)
    for t in range(3):
        rebuilt = {}
        for row, key in enumerate(keys[t].tolist()):
            rebuilt.setdefault(int(key), []).append(row)
        assert {k: v.tolist() for k, v in lsh._tables[t].items()} == rebuilt
