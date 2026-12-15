"""YAML configuration loader, dot-path override applier, and SearchIndex factory.

Role in pipeline:
    Enables zero-code-edit index and metric swapping during experiments and the
    oral defense (`live-swap`). Changing `search.index` (`flat | lsh | ivf | hnsw`)
    or `search.metric` (`cosine | dot | euclidean`) in YAML or via `--override`
    transparently constructs the corresponding `SearchIndex` with consistent
    preprocessing semantics.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

from search.base import SearchIndex
from search.flat import FlatIndex
from search.hnsw import HNSWIndex
from search.ivf import IVFIndex
from search.lsh import LSHIndex
from search.metrics import validate_metric

VALID_INDEX_NAMES: tuple[str, ...] = ("flat", "lsh", "ivf", "hnsw")


def _parse_scalar_value(raw_value: str) -> Any:
    """Parse CLI `--override key=value` scalar strings via YAML scalar rules."""
    parsed = yaml.safe_load(raw_value)
    return parsed


def apply_config_overrides(
    config: dict[str, Any],
    overrides: list[str] | dict[str, Any] | None,
) -> dict[str, Any]:
    """Return a deep-copied config dictionary with dotted overrides applied.

    Example:
        `apply_config_overrides(cfg, ["search.index=ivf", "search.ivf.nprobe=32"])`
    """
    updated = copy.deepcopy(config)
    if not overrides:
        return updated

    items: list[tuple[str, Any]] = []
    if isinstance(overrides, dict):
        items = list(overrides.items())
    else:
        for expr in overrides:
            if "=" not in expr:
                raise ValueError(
                    f"Invalid override {expr!r}; expected dotted 'key.path=value' syntax."
                )
            key_path, raw_val = expr.split("=", 1)
            items.append((key_path.strip(), _parse_scalar_value(raw_val.strip())))

    for key_path, val in items:
        parts = [p for p in key_path.split(".") if p]
        if not parts:
            raise ValueError(f"Empty override key path in {key_path!r}.")
        cursor: dict[str, Any] = updated
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = val

    return updated


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `over` into a copy of `base` (mappings merge, scalars replace)."""
    merged = copy.deepcopy(base)
    for key, val in over.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _load_yaml_with_inherit(path: Path, chain: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Load a YAML mapping, resolving an optional `inherit: <file>` parent (relative path)."""
    resolved = path.resolve()
    if resolved in chain:
        raise ValueError(f"Circular config inheritance: {' -> '.join(map(str, chain + (resolved,)))}")
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if not isinstance(loaded, dict):
        raise ValueError(f"YAML configuration at {path} must define a mapping.")
    parent = loaded.pop("inherit", None)
    if parent is None:
        return loaded
    parent_cfg = _load_yaml_with_inherit(path.parent / str(parent), chain + (resolved,))
    return _deep_merge(parent_cfg, loaded)


def load_config(
    config_path: str | Path,
    overrides: list[str] | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML configuration file and apply optional dotted overrides.

    Supports the shared `inherit: base.yaml` convention used by the variant configs
    (`configs/lstm.yaml`, `configs/gru.yaml`, ...), so every search CLI accepts the
    same config files as Member 1's training CLI. Precedence: parent < file < overrides.
    """
    loaded = _load_yaml_with_inherit(Path(config_path))
    return apply_config_overrides(loaded, overrides=overrides)


VALID_SPLITS: tuple[str, ...] = ("validation", "test", "all")
_SPLIT_ALIASES: dict[str, str] = {"val": "validation", "valid": "validation", "dev": "validation"}


def canonical_split(split: str | None) -> str | None:
    """Map a split name to `validation` / `test`, or `None` for all queries."""
    if split is None:
        return None
    name = str(split).strip().lower()
    name = _SPLIT_ALIASES.get(name, name)
    if name not in VALID_SPLITS:
        raise ValueError(f"Unsupported query split {split!r}. Expected one of {VALID_SPLITS} (or 'val').")
    return None if name == "all" else name


def resolve_split(config: dict[str, Any], override: str | None = None) -> str | None:
    """Query split to evaluate: CLI override > `evaluation.split` > `test`.

    Reported results must use the held-out test queries; validation is for tuning.
    `all` evaluates validation and test together (diagnostics only).
    """
    raw = override if override is not None else config.get("evaluation", {}).get("split", "test")
    return canonical_split(raw)


def variant_name(config: dict[str, Any]) -> str:
    """Artifact directory name for the configured encoder (`<type>` or `<type>_<pooling>`).

    Mirrors Member 1's export naming: mean pooling uses the bare family name, any other
    pooling appends it (`encoder: {type: lstm, pooling: last}` -> `lstm_last`).
    """
    enc_cfg = config.get("encoder", {}) or {}
    enc_type = str(enc_cfg.get("type", "lstm")).strip().lower()
    pooling = enc_cfg.get("pooling")
    if pooling is None:
        return enc_type
    pooling = str(pooling).strip().lower()
    if pooling == "mean" or enc_type.endswith(f"_{pooling}"):
        return enc_type
    return f"{enc_type}_{pooling}"


def config_for_seed(config: dict[str, Any], seed: int | None) -> dict[str, Any]:
    """Copy of `config` whose top-level `seed` matches the embedding run being searched.

    LSH hyperplanes and IVF k-means initialisation are drawn from `seed`, so the
    index randomness varies across seeds 42/43/44 together with the embeddings.
    An explicit `search.lsh.seed` / `search.ivf.seed` still takes precedence.
    """
    if seed is None:
        return config
    return apply_config_overrides(config, {"seed": int(seed)})


def build_index_from_config(
    config: dict[str, Any] | str | Path,
    overrides: list[str] | dict[str, Any] | None = None,
) -> SearchIndex:
    """Instantiate a configured `SearchIndex` from a YAML path or config dictionary."""
    if isinstance(config, (str, Path)):
        cfg = load_config(config, overrides=overrides)
    elif isinstance(config, dict):
        cfg = apply_config_overrides(config, overrides=overrides)
    else:
        raise TypeError(
            f"config must be a dict or YAML file path, got {type(config).__name__}."
        )

    seed = int(cfg.get("seed", 42))
    search_cfg = cfg.get("search")
    if not isinstance(search_cfg, dict):
        raise ValueError("Configuration must contain a 'search' mapping section.")

    index_type = str(search_cfg.get("index", "hnsw")).strip().lower()
    if index_type not in VALID_INDEX_NAMES:
        raise ValueError(
            f"Unsupported search.index {index_type!r}. Expected one of {VALID_INDEX_NAMES}."
        )

    metric = validate_metric(str(search_cfg.get("metric", "cosine")))
    normalize = bool(search_cfg.get("normalize", True))

    if index_type == "flat":
        return FlatIndex(metric=metric, normalize=normalize)

    if index_type == "lsh":
        lsh_cfg = search_cfg.get("lsh") or {}
        return LSHIndex(
            n_bits=int(lsh_cfg.get("n_bits", 12)),
            n_tables=int(lsh_cfg.get("n_tables", 16)),
            metric=metric,
            normalize=normalize,
            fallback=str(lsh_cfg.get("fallback", "none")),
            seed=int(lsh_cfg.get("seed", seed)),
        )

    if index_type == "ivf":
        ivf_cfg = search_cfg.get("ivf") or {}
        return IVFIndex(
            nlist=int(ivf_cfg.get("nlist", 512)),
            nprobe=int(ivf_cfg.get("nprobe", 16)),
            metric=metric,
            normalize=normalize,
            seed=int(ivf_cfg.get("seed", seed)),
        )

    hnsw_cfg = search_cfg.get("hnsw") or {}
    return HNSWIndex(
        M=int(hnsw_cfg.get("M", 32)),
        ef_construction=int(hnsw_cfg.get("ef_construction", 200)),
        ef_search=int(hnsw_cfg.get("ef_search", 64)),
        metric=metric,
        normalize=normalize,
    )


def format_index_params(index: SearchIndex) -> str:
    """Serialize index-specific hyperparameters compactly for CSV benchmark logs."""
    getter = getattr(index, "get_params", None)
    if callable(getter):
        params = getter()
        return json.dumps(params, sort_keys=True, separators=(",", ":"))
    return "{}"


def estimate_index_bytes(index: SearchIndex) -> int:
    """Query the exact/estimated byte footprint of a built `SearchIndex`."""
    sizer = getattr(index, "index_bytes", None)
    if callable(sizer):
        return int(sizer())
    return 0
