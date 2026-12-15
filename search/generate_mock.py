"""Seeded synthetic corpus and query generator for standalone testing & benchmarks.

Role in pipeline:
    Allows Member 2's similarity search engine to be developed, unit-tested,
    and benchmarked end-to-end without waiting on Member 1's trained neural
    checkpoints or PyTorch dependencies.

Design choices:
    - Uses strictly non-contiguous int64 corpus IDs (`1000 + 2 * arange(n)`)
      and distinct non-contiguous query IDs (`10_000_000 + 2 * arange(q)`) so
      any index bug that returns 0..N-1 internal row offsets instead of mapped
      corpus IDs fails immediately and loudly.
    - Generates raw, unnormalized `float32` vectors with heterogeneous row norms
      in `[0.5, 3.0]` so raw inner product, raw L2, and unit-normalized cosine
      genuinely behave differently (mirroring real neural/GloVe exports).
    - Plants a known target corpus neighbor for each query (`planted_neighbor_ids.npy`)
      in both `random` and `clustered` modes so semantic recall and ANN recall
      can both be verified on mock artifacts.
    - All Gaussian noise is scaled by `1/sqrt(d)`. A standard-normal noise vector in
      R^d has norm ~sqrt(d) (16 at d=256), so unscaled noise would swamp the unit
      centroid/planted directions and destroy the intended geometry. With scaling,
      `cluster_spread` and `query_noise` are the *norms* of the perturbations
      relative to unit directions, independent of d.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def generate_mock_dataset(
    out_dir: str | Path,
    mode: str = "clustered",
    n: int = 10_000,
    d: int = 256,
    q: int = 200,
    seed: int = 42,
    encoder_name: str = "mock",
    checkpoint_name: str | None = None,
    cluster_spread: float = 0.6,
    query_noise: float = 0.3,
) -> dict[str, Any]:
    """Generate and save a seeded synthetic dataset matching the frozen `.npy` contract.

    Args:
        out_dir: Destination directory where `.npy` files and `metadata.json` are saved.
        mode: `"random"` (isotropic directions) or `"clustered"` (Gaussian mixture).
        n: Number of corpus vectors (`N >= 1`).
        d: Vector dimensionality (`d >= 2`; never hardcoded so 256-d and 300-d both work).
        q: Number of query vectors (`Q >= 1`).
        seed: Deterministic PRNG seed (`np.random.default_rng(seed)`).
        encoder_name: Provenance encoder identifier written to `metadata.json`.
        checkpoint_name: Optional provenance checkpoint tag written to `metadata.json`.
        cluster_spread: Norm of the within-cluster perturbation of a unit centroid
            (`clustered` mode). 0.6 gives cluster-mate cosines around 0.74.
        query_noise: Norm of the perturbation turning a planted corpus direction
            into its query (cosine to the planted neighbor around 0.96).

    Returns:
        The metadata dictionary written to `out_dir / "metadata.json"`.
    """
    cleaned_mode = mode.strip().lower()
    if cleaned_mode not in ("random", "clustered"):
        raise ValueError(f"mode must be 'random' or 'clustered', got {mode!r}.")
    if n < 1 or d < 1 or q < 1:
        raise ValueError(f"n, d, and q must all be >= 1; got n={n}, d={d}, q={q}.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    inv_sqrt_d = 1.0 / np.sqrt(float(d))

    if cleaned_mode == "random":
        # Isotropic Gaussian directions on R^d: pairwise angles concentrate near 90 deg.
        directions = rng.standard_normal((n, d))
    else:
        # Clustered Gaussian mixture mimicking semantic question topics in embedding space.
        n_clusters = max(4, min(128, int(round(np.sqrt(n)))))
        centroids = rng.standard_normal((n_clusters, d))
        centroids /= np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8)
        assignments = rng.integers(0, n_clusters, size=n)
        intra_noise = cluster_spread * inv_sqrt_d * rng.standard_normal((n, d))
        directions = centroids[assignments] + intra_noise

    # Normalize base directions first, then scale by heterogeneous positive norms
    # in [0.5, 3.0] so exported vectors are guaranteed non-zero AND unnormalized.
    dir_norms = np.linalg.norm(directions, axis=1, keepdims=True)
    # Guard the astronomically unlikely exact-zero Gaussian draw.
    dir_norms = np.where(dir_norms == 0.0, 1.0, dir_norms)
    unit_corpus = directions / dir_norms

    corpus_magnitudes = rng.uniform(0.5, 3.0, size=(n, 1))
    corpus_embeddings = np.ascontiguousarray(
        (unit_corpus * corpus_magnitudes).astype(np.float32)
    )

    # Non-contiguous int64 IDs (1000, 1002, 1004, ...) expose any index that
    # mistakenly returns internal 0-based row positions instead of real IDs.
    corpus_ids = np.ascontiguousarray(1000 + 2 * np.arange(n, dtype=np.int64))

    # Plant one true semantic neighbor per query by perturbing a chosen corpus direction
    # and scaling by an independent query magnitude in [0.5, 3.0].
    planted_rows = rng.integers(0, n, size=q)
    planted_neighbor_ids = np.ascontiguousarray(corpus_ids[planted_rows], dtype=np.int64)

    query_dirs = unit_corpus[planted_rows] + query_noise * inv_sqrt_d * rng.standard_normal((q, d))
    q_norms = np.linalg.norm(query_dirs, axis=1, keepdims=True)
    q_norms = np.where(q_norms == 0.0, 1.0, q_norms)
    query_magnitudes = rng.uniform(0.5, 3.0, size=(q, 1))
    query_embeddings = np.ascontiguousarray(
        ((query_dirs / q_norms) * query_magnitudes).astype(np.float32)
    )
    query_ids = np.ascontiguousarray(10_000_000 + 2 * np.arange(q, dtype=np.int64))

    np.save(out_path / "corpus_embeddings.npy", corpus_embeddings, allow_pickle=False)
    np.save(out_path / "corpus_ids.npy", corpus_ids, allow_pickle=False)
    np.save(out_path / "query_embeddings.npy", query_embeddings, allow_pickle=False)
    np.save(out_path / "query_ids.npy", query_ids, allow_pickle=False)
    np.save(out_path / "planted_neighbor_ids.npy", planted_neighbor_ids, allow_pickle=False)

    resolved_ckpt = checkpoint_name or f"{encoder_name}-{cleaned_mode}-d{d}-seed{seed}"
    metadata: dict[str, Any] = {
        "source": "mock",
        "mode": cleaned_mode,
        "encoder": encoder_name,
        "checkpoint": resolved_ckpt,
        "seed": int(seed),
        "n_corpus": int(n),
        "n_queries": int(q),
        "output_dim": int(d),
        "normalized": False,
        "id_scheme": "1000 + 2 * arange(n)",
        "cluster_spread": float(cluster_spread) if cleaned_mode == "clustered" else None,
        "query_noise": float(query_noise),
        "noise_scaling": "1/sqrt(d)",
    }
    with (out_path / "metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)

    return metadata


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate seeded synthetic embeddings for Similarity Search testing."
    )
    parser.add_argument(
        "--mode",
        choices=("random", "clustered"),
        default="clustered",
        help="Vector distribution mode: isotropic 'random' or Gaussian 'clustered'.",
    )
    parser.add_argument("--n", type=int, default=10_000, help="Number of corpus vectors.")
    parser.add_argument("--d", type=int, default=256, help="Embedding dimensionality.")
    parser.add_argument("--q", type=int, default=200, help="Number of query vectors.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    parser.add_argument(
        "--out",
        type=str,
        default="artifacts/mock/10k",
        help="Output directory for generated .npy files and metadata.json.",
    )
    parser.add_argument(
        "--encoder",
        type=str,
        default="mock",
        help="Optional encoder name written into metadata.json provenance.",
    )
    parser.add_argument("--cluster-spread", type=float, default=0.6, help="Within-cluster perturbation norm (clustered mode).")
    parser.add_argument("--query-noise", type=float, default=0.3, help="Query perturbation norm relative to its planted neighbour.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    meta = generate_mock_dataset(
        out_dir=args.out,
        mode=args.mode,
        n=args.n,
        d=args.d,
        q=args.q,
        seed=args.seed,
        encoder_name=args.encoder,
        cluster_spread=args.cluster_spread,
        query_noise=args.query_noise,
    )
    print(
        f"[generate_mock] Saved {meta['n_corpus']}x{meta['output_dim']} corpus and "
        f"{meta['n_queries']} queries ({meta['mode']}) to {Path(args.out).resolve()}"
    )


if __name__ == "__main__":
    main()
