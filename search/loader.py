"""Shared artifact and mock-dataset loader with provenance and alignment checks.

Role in pipeline:
    Bridges Member 1's exported `.npy` / `.json` / `.csv` artifacts and Member 2's
    search & evaluation stack. Supports both:
      1. The canonical multi-encoder layout under `artifacts/`:
           - `corpus.csv` (`qid,text`)
           - `queries.csv` (`qid,text,split`)
           - `ground_truth.json` (`{"<qid>": [pos_id, ...]}` -> int keys on load)
           - `subsets/corpus_<N>.npy`
           - `embeddings/<encoder>/seed_<seed>/{corpus_embeddings.npy,
             corpus_ids.npy, query_embeddings.npy, query_ids.npy, metadata.json}`
      2. A direct `--artifacts-dir` override (e.g. `artifacts/mock/10k`) containing
         the `.npy` arrays and `metadata.json` directly, without requiring CSVs or
         `ground_truth.json` (synthesizing ground truth from `planted_neighbor_ids.npy`
         when present).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from search.base import validate_embeddings, validate_ids


@dataclass(frozen=True)
class ArtifactBundle:
    """Validated in-memory representation of a corpus + query retrieval dataset."""

    corpus_embeddings: np.ndarray
    corpus_ids: np.ndarray
    query_embeddings: np.ndarray
    query_ids: np.ndarray
    metadata: dict[str, Any]
    source: str
    encoder: str
    query_encoder: str
    seed: int
    artifact_identity: str
    ground_truth: dict[int, list[int]] | None = None
    planted_neighbor_ids: np.ndarray | None = None
    corpus_df: pd.DataFrame | None = field(default=None, repr=False)
    queries_df: pd.DataFrame | None = field(default=None, repr=False)
    query_split: str | None = None


# Split names written by Member 1 (`validation`, `test`) and accepted aliases.
_SPLIT_EQUIVALENTS: dict[str, frozenset[str]] = {
    "validation": frozenset({"validation", "val", "valid", "dev"}),
    "test": frozenset({"test"}),
}

# Keys every real (`source: qqp`) Member 1 export must carry.
REQUIRED_REAL_METADATA_KEYS: tuple[str, ...] = ("encoder", "seed", "dimension", "normalized", "checkpoint_id")


def _canonical_split_name(split: str) -> str:
    name = str(split).strip().lower()
    for canonical, names in _SPLIT_EQUIVALENTS.items():
        if name in names:
            return canonical
    raise ValueError(f"Unsupported query split {split!r}; expected 'validation' (or 'val') or 'test'.")


def validate_export_metadata(
    meta: dict[str, Any],
    embeddings: np.ndarray,
    expected_seed: int | None,
    path: Path,
) -> None:
    """Check metadata against the arrays it describes (dimension, seed, raw vectors).

    Real QQP exports must carry every key in `REQUIRED_REAL_METADATA_KEYS`; other
    sources (mock, synthetic, legacy fixtures) are checked only for the keys present.
    """
    source = str(meta.get("source", "")).lower()
    if source == "qqp":
        missing = [k for k in REQUIRED_REAL_METADATA_KEYS if k not in meta]
        if missing:
            raise ValueError(f"metadata.json at {path} is missing required key(s): {missing}.")
    dim = meta.get("dimension", meta.get("output_dim"))
    if dim is not None and int(dim) != int(embeddings.shape[1]):
        raise ValueError(
            f"metadata.json at {path} declares dimension {dim}, but embeddings have d={embeddings.shape[1]}."
        )
    if expected_seed is not None and "seed" in meta and int(meta["seed"]) != int(expected_seed):
        raise ValueError(
            f"metadata.json at {path} declares seed {meta['seed']}, but it was loaded as seed_{expected_seed}."
        )
    if meta.get("normalized") is True:
        raise ValueError(
            f"metadata.json at {path} declares normalized=true; the contract requires raw vectors "
            "(normalization is a search-time choice)."
        )


def load_ground_truth_json(path: str | Path) -> dict[int, list[int]]:
    """Load `ground_truth.json` and convert JSON string keys to Python `int` IDs."""
    gt_path = Path(path)
    with gt_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise ValueError(f"ground_truth.json must map query IDs to lists, got {type(raw).__name__}.")

    converted: dict[int, list[int]] = {}
    for key_str, values in raw.items():
        qid = int(key_str)
        if qid < 0:
            raise ValueError(f"Negative query ID {qid} in {gt_path}.")
        if not isinstance(values, list):
            raise ValueError(f"ground_truth[{key_str!r}] must be a list of int IDs.")
        pos_ids = [int(v) for v in values]
        if any(v < 0 for v in pos_ids):
            raise ValueError(f"ground_truth[{key_str!r}] contains negative corpus ID.")
        converted[qid] = pos_ids
    return converted


def _load_npy_strict(path: Path, name: str) -> np.ndarray:
    """Load a `.npy` array with `allow_pickle=False` per frozen security contract."""
    if not path.exists():
        raise FileNotFoundError(f"Required artifact {name} not found at {path}.")
    return np.load(path, allow_pickle=False)


def _load_metadata(path: Path) -> dict[str, Any]:
    """Load `metadata.json` from an embedding directory."""
    if not path.exists():
        raise FileNotFoundError(f"Required metadata.json not found at {path}.")
    with path.open("r", encoding="utf-8") as fh:
        meta = json.load(fh)
    if not isinstance(meta, dict):
        raise ValueError(f"metadata.json at {path} must contain a JSON object.")
    return meta


def _extract_space_signature(
    meta: dict[str, Any],
    role: str,
    fallback_encoder: str | None = None,
) -> tuple[str, str | None, str | None]:
    """Extract `(encoder, checkpoint, pooling)` provenance for corpus or query role.

    Supports both flat metadata (`{"encoder": "lstm", "checkpoint": "..."}`) and
    split role metadata (`{"corpus_encoder": ..., "query_encoder": ...}` or nested
    `{"corpus": {...}, "queries": {...}}`).
    """
    role_key = "corpus" if role == "corpus" else "query"
    nested_key = "corpus" if role == "corpus" else "queries"

    nested = meta.get(nested_key) if isinstance(meta.get(nested_key), dict) else {}

    encoder = (
        meta.get(f"{role_key}_encoder")
        or nested.get("encoder")
        or meta.get("encoder")
        or meta.get("encoder_type")
        or fallback_encoder
        or "unknown"
    )
    checkpoint = (
        meta.get(f"{role_key}_checkpoint")
        or nested.get("checkpoint")
        or meta.get("checkpoint")
        or meta.get("checkpoint_id")
        or meta.get("model_checkpoint")
    )
    pooling = (
        meta.get(f"{role_key}_pooling")
        or nested.get("pooling")
        or meta.get("pooling")
    )
    return (
        str(encoder),
        str(checkpoint) if checkpoint is not None else None,
        str(pooling) if pooling is not None else None,
    )


def _verify_space_compatibility(
    corpus_meta: dict[str, Any],
    query_meta: dict[str, Any],
    fallback_corpus_encoder: str | None,
    fallback_query_encoder: str | None,
    allow_incompatible_space: bool,
) -> tuple[str, str]:
    """Reject mismatched encoder/checkpoint provenance unless explicitly overridden."""
    c_enc, c_ckpt, c_pool = _extract_space_signature(
        corpus_meta, role="corpus", fallback_encoder=fallback_corpus_encoder
    )
    q_enc, q_ckpt, q_pool = _extract_space_signature(
        query_meta, role="query", fallback_encoder=fallback_query_encoder
    )

    mismatches: list[str] = []
    if c_enc != q_enc:
        mismatches.append(f"encoder ({c_enc!r} vs {q_enc!r})")
    if c_ckpt != q_ckpt and (c_ckpt is not None or q_ckpt is not None):
        mismatches.append(f"checkpoint ({c_ckpt!r} vs {q_ckpt!r})")
    if c_pool != q_pool and (c_pool is not None and q_pool is not None):
        mismatches.append(f"pooling ({c_pool!r} vs {q_pool!r})")

    if mismatches and not allow_incompatible_space:
        joined = ", ".join(mismatches)
        raise ValueError(
            f"Incompatible embedding space between corpus and queries: {joined}. "
            "Pass allow_incompatible_space=True ONLY when intentionally testing "
            "cross-space failure (Experiment E6)."
        )
    return c_enc, q_enc


def _apply_corpus_subset(
    corpus_embeddings: np.ndarray,
    corpus_ids: np.ndarray,
    corpus_size: int | None,
    subsets_dir: Path | None,
    is_direct_bundle: bool,
    allow_prefix: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter corpus down to a requested nested subset while preserving ID alignment.

    Real exports must use the frozen `subsets/corpus_<N>.npy` manifests: a silent
    prefix could select a different corpus than the one every other result used.
    `allow_prefix=False` (real data) therefore raises when the manifest is missing.
    """
    if corpus_size is None or corpus_size == corpus_ids.shape[0]:
        return corpus_embeddings, corpus_ids

    if corpus_size < 1:
        raise ValueError(f"corpus_size must be >= 1, got {corpus_size}.")

    subset_file = (
        subsets_dir / f"corpus_{corpus_size}.npy" if subsets_dir is not None else None
    )
    if subset_file is not None and subset_file.exists():
        subset_ids_raw = _load_npy_strict(subset_file, f"subsets/corpus_{corpus_size}.npy")
        subset_ids = validate_ids(subset_ids_raw, name=f"corpus_{corpus_size}_ids")

        # Map each corpus ID to its row index so subset ordering & row alignment
        # (`corpus_embeddings[i] <-> corpus_ids[i]`) are strictly preserved.
        sort_order = np.argsort(corpus_ids)
        sorted_corpus_ids = corpus_ids[sort_order]
        positions = np.searchsorted(sorted_corpus_ids, subset_ids)
        in_bounds = positions < sorted_corpus_ids.shape[0]
        matched = np.zeros(subset_ids.shape[0], dtype=bool)
        matched[in_bounds] = sorted_corpus_ids[positions[in_bounds]] == subset_ids[in_bounds]
        if not np.all(matched):
            missing_count = int(np.sum(~matched))
            raise ValueError(
                f"Subset file {subset_file} references {missing_count} ID(s) absent "
                "from corpus_ids.npy."
            )
        row_indices = sort_order[positions]
        return (
            np.ascontiguousarray(corpus_embeddings[row_indices], dtype=np.float32),
            np.ascontiguousarray(corpus_ids[row_indices], dtype=np.int64),
        )

    if corpus_size > corpus_ids.shape[0]:
        if is_direct_bundle:
            # Direct `--artifacts-dir` mock bundles (e.g. `artifacts/mock/10k`) are
            # already pre-sized on disk while `configs/default.yaml` defaults to
            # `data.corpus_size: 100000`; use the full mock bundle seamlessly.
            return corpus_embeddings, corpus_ids
        raise ValueError(
            f"Requested corpus_size={corpus_size} exceeds available corpus rows "
            f"({corpus_ids.shape[0]}) and no subset file exists."
        )

    if not allow_prefix:
        raise FileNotFoundError(
            f"Subset manifest {subset_file} not found for corpus_size={corpus_size}. Real exports "
            "must be sliced with the frozen subsets/ manifests, not an implicit prefix."
        )

    # Mock/synthetic bundles without manifests: take the deterministic nested
    # prefix `[:corpus_size]` so 10k is nested inside 100k inside 500k.
    if is_direct_bundle or subset_file is None or not subset_file.exists():
        return (
            np.ascontiguousarray(corpus_embeddings[:corpus_size], dtype=np.float32),
            np.ascontiguousarray(corpus_ids[:corpus_size], dtype=np.int64),
        )

    return corpus_embeddings, corpus_ids


def _synthesize_mock_ground_truth(
    query_ids: np.ndarray,
    planted_neighbor_ids: np.ndarray,
) -> dict[int, list[int]]:
    """Build a `qid -> [planted_corpus_ids]` mapping from mock planted neighbors."""
    if planted_neighbor_ids.ndim == 1:
        if planted_neighbor_ids.shape[0] != query_ids.shape[0]:
            raise ValueError(
                f"planted_neighbor_ids length ({planted_neighbor_ids.shape[0]}) != "
                f"query_ids length ({query_ids.shape[0]})."
            )
        return {
            int(qid): [int(pid)] if int(pid) >= 0 else []
            for qid, pid in zip(query_ids, planted_neighbor_ids)
        }
    if planted_neighbor_ids.ndim == 2 and planted_neighbor_ids.shape[0] == query_ids.shape[0]:
        return {
            int(qid): [int(pid) for pid in row if int(pid) >= 0]
            for qid, row in zip(query_ids, planted_neighbor_ids)
        }
    raise ValueError(
        f"Invalid planted_neighbor_ids shape {planted_neighbor_ids.shape} for "
        f"{query_ids.shape[0]} queries."
    )


def _resolve_embedding_dir(
    root: Path,
    encoder: str | None,
    seed: int | None,
) -> tuple[Path, bool]:
    """Resolve either a direct bundle directory (`--artifacts-dir`) or real layout."""
    if (root / "corpus_embeddings.npy").exists():
        return root, True

    if encoder is None or seed is None:
        raise FileNotFoundError(
            f"No direct corpus_embeddings.npy found in {root}, and encoder/seed "
            f"({encoder!r}, {seed!r}) were not both provided to locate "
            "embeddings/<encoder>/seed_<seed>/."
        )
    candidate = root / "embeddings" / str(encoder) / f"seed_{int(seed)}"
    if not candidate.exists():
        raise FileNotFoundError(
            f"Embedding directory not found at {candidate} (nor direct bundle at {root})."
        )
    return candidate, False


def load_artifacts(
    artifacts_root: str | Path = "artifacts",
    encoder: str | None = "lstm",
    seed: int | None = 42,
    corpus_size: int | None = None,
    artifacts_dir: str | Path | None = None,
    query_encoder: str | None = None,
    query_seed: int | None = None,
    query_artifacts_dir: str | Path | None = None,
    allow_incompatible_space: bool = False,
    load_text_csvs: bool = False,
    split: str | None = None,
) -> ArtifactBundle:
    """Load and validate corpus/query embeddings, IDs, metadata, and ground truth.

    Args:
        artifacts_root: Root `artifacts/` directory for the shared real layout.
        encoder: Encoder name under `artifacts/embeddings/<encoder>/seed_<seed>`.
        seed: Random seed directory suffix (`seed_<seed>`).
        corpus_size: Optional target subset size (uses `subsets/corpus_<N>.npy`
            when available, or deterministic prefix in mock/direct bundles).
        artifacts_dir: Optional `--artifacts-dir` override pointing directly to
            a mock folder (e.g. `artifacts/mock/10k`) or alternative root.
        query_encoder: Optional override encoder for queries (used in Experiment E6).
        query_seed: Optional override seed for queries (defaults to `seed`).
        query_artifacts_dir: Optional separate direct folder for query artifacts.
        allow_incompatible_space: Must remain `False` for all normal search runs;
            set `True` exclusively in Experiment E6 to study mismatched encoders.
        load_text_csvs: If True and `corpus.csv` / `queries.csv` exist, load them.
        split: Optional query split filter: `"validation"` (alias `"val"`) or `"test"`,
            selected by the `split` column of `queries.csv`. Required to exist for real
            exports; ignored (with `query_split=None`) for mock bundles without CSVs.

    Returns:
        Validated `ArtifactBundle` ready for `SearchIndex.build()` and `.search()`.
    """
    base_path = Path(artifacts_dir) if artifacts_dir is not None else Path(artifacts_root)
    corpus_dir, is_direct = _resolve_embedding_dir(base_path, encoder=encoder, seed=seed)

    if query_artifacts_dir is not None:
        q_base = Path(query_artifacts_dir)
        query_dir, _ = _resolve_embedding_dir(
            q_base,
            encoder=query_encoder or encoder,
            seed=query_seed if query_seed is not None else seed,
        )
    elif query_encoder is not None and (
        query_encoder != encoder or (query_seed is not None and query_seed != seed)
    ):
        if is_direct:
            raise ValueError(
                "query_encoder override requires the standard artifacts_root layout "
                "or an explicit query_artifacts_dir."
            )
        query_dir, _ = _resolve_embedding_dir(
            base_path,
            encoder=query_encoder,
            seed=query_seed if query_seed is not None else seed,
        )
    else:
        query_dir = corpus_dir

    corpus_meta = _load_metadata(corpus_dir / "metadata.json")
    query_meta = (
        corpus_meta
        if query_dir == corpus_dir
        else _load_metadata(query_dir / "metadata.json")
    )

    c_enc_name, q_enc_name = _verify_space_compatibility(
        corpus_meta=corpus_meta,
        query_meta=query_meta,
        fallback_corpus_encoder=encoder,
        fallback_query_encoder=query_encoder or encoder,
        allow_incompatible_space=allow_incompatible_space,
    )

    is_mock = is_direct or str(corpus_meta.get("source", "")).lower() == "mock"

    raw_corpus_emb = _load_npy_strict(corpus_dir / "corpus_embeddings.npy", "corpus_embeddings.npy")
    raw_corpus_ids = _load_npy_strict(corpus_dir / "corpus_ids.npy", "corpus_ids.npy")
    raw_query_emb = _load_npy_strict(query_dir / "query_embeddings.npy", "query_embeddings.npy")
    raw_query_ids = _load_npy_strict(query_dir / "query_ids.npy", "query_ids.npy")

    corpus_emb = validate_embeddings(raw_corpus_emb, name="corpus_embeddings")
    corpus_ids = validate_ids(
        raw_corpus_ids,
        expected_len=corpus_emb.shape[0],
        name="corpus_ids",
        require_unique=True,
    )

    query_emb = validate_embeddings(
        raw_query_emb,
        name="query_embeddings",
        expected_dim=corpus_emb.shape[1],
    )
    query_ids = validate_ids(
        raw_query_ids,
        expected_len=query_emb.shape[0],
        name="query_ids",
        require_unique=True,
    )

    # Seed/directory consistency is enforced for real exports; mock fixtures may
    # deliberately store differently seeded spaces under one seed folder.
    validate_export_metadata(corpus_meta, corpus_emb, None if is_mock else seed, corpus_dir / "metadata.json")
    if query_dir != corpus_dir:
        query_is_mock = str(query_meta.get("source", "")).lower() == "mock" or is_direct
        validate_export_metadata(
            query_meta,
            query_emb,
            None if query_is_mock else (query_seed if query_seed is not None else seed),
            query_dir / "metadata.json",
        )

    root_for_shared = corpus_dir if is_direct else base_path
    subsets_dir = root_for_shared / "subsets"
    corpus_emb, corpus_ids = _apply_corpus_subset(
        corpus_embeddings=corpus_emb,
        corpus_ids=corpus_ids,
        corpus_size=corpus_size,
        subsets_dir=subsets_dir,
        is_direct_bundle=is_direct,
        allow_prefix=is_mock,
    )

    # Optional text CSVs (`corpus.csv`, `queries.csv`) and optional query split filtering.
    corpus_df: pd.DataFrame | None = None
    queries_df: pd.DataFrame | None = None
    corpus_csv_path = root_for_shared / "corpus.csv"
    queries_csv_path = root_for_shared / "queries.csv"

    resolved_split: str | None = None
    if split is not None and not queries_csv_path.exists() and not is_mock:
        raise FileNotFoundError(
            f"Requested split={split!r}, but {queries_csv_path} does not exist; real exports "
            "select queries by the split column of queries.csv."
        )
    if (load_text_csvs or split is not None) and queries_csv_path.exists():
        queries_df = pd.read_csv(queries_csv_path)
        if not {"qid", "text"}.issubset(queries_df.columns):
            raise ValueError(f"{queries_csv_path} must contain columns 'qid' and 'text'.")
        if split is not None:
            if "split" not in queries_df.columns:
                raise ValueError(
                    f"Requested split={split!r}, but {queries_csv_path} has no 'split' column."
                )
            resolved_split = _canonical_split_name(split)
            names = _SPLIT_EQUIVALENTS[resolved_split]
            split_col = queries_df["split"].astype(str).str.strip().str.lower()
            allowed_qids = set(
                queries_df.loc[split_col.isin(names), "qid"].astype(int).tolist()
            )
            keep_mask = np.isin(query_ids, np.fromiter(allowed_qids, dtype=np.int64))
            if not np.any(keep_mask):
                raise ValueError(f"No queries matched split={split!r} in {queries_csv_path}.")
            query_emb = np.ascontiguousarray(query_emb[keep_mask], dtype=np.float32)
            query_ids = np.ascontiguousarray(query_ids[keep_mask], dtype=np.int64)

    if load_text_csvs and corpus_csv_path.exists():
        corpus_df = pd.read_csv(corpus_csv_path)
        if not {"qid", "text"}.issubset(corpus_df.columns):
            raise ValueError(f"{corpus_csv_path} must contain columns 'qid' and 'text'.")

    # Ground truth resolution: prefer `ground_truth.json`, else synthesize from
    # `planted_neighbor_ids.npy` in mock bundles when query and corpus spaces match.
    gt_dict: dict[int, list[int]] | None = None
    planted: np.ndarray | None = None

    gt_candidates = [
        root_for_shared / "ground_truth.json",
        corpus_dir / "ground_truth.json",
    ]
    for gt_path in gt_candidates:
        if gt_path.exists():
            gt_dict = load_ground_truth_json(gt_path)
            break

    planted_path = corpus_dir / "planted_neighbor_ids.npy"
    if planted_path.exists() and query_dir == corpus_dir:
        planted_raw = _load_npy_strict(planted_path, "planted_neighbor_ids.npy")
        planted = np.ascontiguousarray(planted_raw, dtype=np.int64)
        if gt_dict is None and planted.shape[0] == query_ids.shape[0]:
            gt_dict = _synthesize_mock_ground_truth(query_ids, planted)

    resolved_seed = int(
        corpus_meta.get("seed", seed if seed is not None else 42)
    )
    resolved_source = str(
        corpus_meta.get("source", "mock" if is_direct else "real")
    )
    identity = f"{corpus_dir.resolve()}::n={corpus_ids.shape[0]}::enc={c_enc_name}::seed={resolved_seed}"

    merged_meta = dict(corpus_meta)
    if query_dir != corpus_dir:
        merged_meta["query_metadata"] = query_meta

    return ArtifactBundle(
        corpus_embeddings=corpus_emb,
        corpus_ids=corpus_ids,
        query_embeddings=query_emb,
        query_ids=query_ids,
        metadata=merged_meta,
        source=resolved_source,
        encoder=c_enc_name,
        query_encoder=q_enc_name,
        seed=resolved_seed,
        artifact_identity=identity,
        ground_truth=gt_dict,
        planted_neighbor_ids=planted,
        corpus_df=corpus_df,
        queries_df=queries_df,
        query_split=resolved_split,
    )
