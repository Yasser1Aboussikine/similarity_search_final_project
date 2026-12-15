"""Shared YAML configuration: base + variant inheritance + dotted CLI overrides.

Precedence (lowest to highest): `configs/base.yaml` < variant file (e.g.
`configs/gru.yaml`) < explicit `--override key.path=value` / `--seed` CLI flags.

A variant file names its parent with a top-level `inherit:` key (path relative to
the variant file). Nested mappings are merged key by key; scalars and lists in the
child replace the parent's. Member 2's `search` and `evaluation` keys are preserved.
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any

import yaml

KNOWN_KEYS: dict[str, set[str] | None] = {
    "seed": None,
    "inherit": None,
    "data": {
        "corpus_size", "split_seed", "artifacts_root", "qqp_path", "glove_path",
        "validation_queries", "test_queries", "subset_sizes", "supervised_ratios",
        "processed_dir", "source", "id_conflict_policy", "max_group_fraction",
        "min_train_pairs",
    },
    "encoder": {
        "type", "pooling", "word_embedding_dim", "hidden_dim", "recurrent_layers",
        "transformer_layers", "attention_heads", "feedforward_dim", "dropout",
        "freeze_word_embeddings", "output_dim",
    },
    "text": {"max_length", "lowercase", "padding"},
    "training": {
        "optimizer", "learning_rate", "batch_size", "weight_decay", "margin",
        "gradient_clip_norm", "max_epochs", "patience", "gpu_budget_minutes_per_seed",
        "mixed_precision", "max_steps_per_epoch", "num_workers", "validation_reserve_factor",
    },
    "search": None,       # owned by Member 2; passed through untouched
    "evaluation": None,   # shared; Member 1 adds inference_batch_size / cpu_threads
    "paths": {"checkpoints_root", "results_root", "vocab_dir"},
}


def deep_merge(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, val in child.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config {path} must be a YAML mapping.")
    return data


def _load_with_inheritance(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"Circular config inheritance through {path}.")
    data = _load_yaml(path)
    parent = data.pop("inherit", None)
    if parent is None:
        return data
    parent_path = (path.parent / str(parent)).resolve()
    if not parent_path.exists():
        raise FileNotFoundError(f"Config {path} inherits missing file {parent_path}.")
    return deep_merge(_load_with_inheritance(parent_path, seen + (path,)), data)


def apply_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    out = copy.deepcopy(cfg)
    for expr in overrides or []:
        if "=" not in expr:
            raise ValueError(f"Invalid override {expr!r}; expected key.path=value.")
        key, raw = expr.split("=", 1)
        parts = [p for p in key.strip().split(".") if p]
        if not parts:
            raise ValueError(f"Empty override key in {expr!r}.")
        cursor = out
        for part in parts[:-1]:
            if not isinstance(cursor.get(part), dict):
                cursor[part] = {}
            cursor = cursor[part]
        cursor[parts[-1]] = yaml.safe_load(raw.strip())
    return out


def validate_config(cfg: dict[str, Any]) -> None:
    """Warn on unknown keys; raise on structurally invalid sections."""
    for key, val in cfg.items():
        if key not in KNOWN_KEYS:
            warnings.warn(f"Unknown top-level config key {key!r} (kept as extension field).")
            continue
        allowed = KNOWN_KEYS[key]
        if allowed is None:
            continue
        if not isinstance(val, dict):
            raise ValueError(f"Config section {key!r} must be a mapping, got {type(val).__name__}.")
        for sub in val:
            if sub not in allowed:
                warnings.warn(f"Unknown config key {key}.{sub!r} (kept as extension field).")
    text = cfg.get("text", {})
    if int(text.get("max_length", 64)) < 1:
        raise ValueError("text.max_length must be >= 1.")
    if str(text.get("padding", "right")) != "right":
        raise ValueError("Only right padding is supported (text.padding: right).")
    if not bool(text.get("lowercase", True)):
        raise ValueError("The shared tokenizer contract is lowercase (text.lowercase: true).")


def load_config(
    path: str | Path,
    overrides: list[str] | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Load a config with inheritance, apply overrides and optional seed, validate it."""
    cfg = _load_with_inheritance(Path(path))
    cfg = apply_overrides(cfg, overrides)
    if seed is not None:
        cfg["seed"] = int(seed)
    validate_config(cfg)
    return cfg


def save_resolved(cfg: dict[str, Any], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)


def variant_name(cfg: dict[str, Any]) -> str:
    """Artifact/run name: plain family for mean pooling, `<family>_<pooling>` otherwise."""
    enc = cfg.get("encoder", {})
    family = str(enc.get("type", "lstm")).strip().lower()
    pooling = str(enc.get("pooling", "mean")).strip().lower()
    return family if pooling == "mean" else f"{family}_{pooling}"


class Paths:
    """Resolved filesystem locations derived from a config (relative to `root`)."""

    def __init__(self, cfg: dict[str, Any], root: str | Path = ".") -> None:
        root = Path(root)
        data = cfg.get("data", {})
        paths = cfg.get("paths", {})
        self.root = root
        self.processed = root / str(data.get("processed_dir", "data/processed"))
        self.artifacts = root / str(data.get("artifacts_root", "artifacts"))
        self.vocab = root / str(paths.get("vocab_dir", Path(str(data.get("processed_dir", "data/processed"))) / "vocab"))
        self.checkpoints = root / str(paths.get("checkpoints_root", "checkpoints"))
        self.results = root / str(paths.get("results_root", "results/member1"))
        self.qqp = root / str(data.get("qqp_path", "data/raw/questions.csv"))
        self.glove = root / str(data.get("glove_path", "data/raw/glove.6B.300d.txt"))

    def run_dir(self, variant: str, seed: int) -> Path:
        return self.checkpoints / variant / f"seed_{int(seed)}"

    def export_dir(self, variant: str, seed: int) -> Path:
        return self.artifacts / "embeddings" / variant / f"seed_{int(seed)}"
