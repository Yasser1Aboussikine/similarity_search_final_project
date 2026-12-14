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


def load_config(
    config_path: str | Path,
    overrides: list[str] | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load a YAML configuration file and apply optional dotted overrides."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    if not isinstance(loaded, dict):
        raise ValueError(f"YAML configuration at {path} must define a mapping.")
    return apply_config_overrides(loaded, overrides=overrides)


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
