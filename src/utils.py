"""Small shared helpers: hashing, atomic writes, seeding, run metadata."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 hex digest of a file's bytes, streamed."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def id_set_fingerprint(ids: np.ndarray) -> str:
    """SHA-256 over sorted IDs encoded as little-endian int64 bytes."""
    arr = np.sort(np.asarray(ids, dtype=np.int64)).astype("<i8", copy=False)
    return "sha256:" + sha256_bytes(np.ascontiguousarray(arr).tobytes())


def id_order_fingerprint(ids: np.ndarray) -> str:
    """SHA-256 over IDs in their given order (little-endian int64)."""
    arr = np.asarray(ids, dtype=np.int64).astype("<i8", copy=False)
    return "sha256:" + sha256_bytes(np.ascontiguousarray(arr).tobytes())


def _atomic_replace(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)


def write_json(path: str | Path, obj: Any, indent: int = 2) -> None:
    """Write JSON atomically (temporary sibling then rename), UTF-8, LF endings."""
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=final.name + ".", suffix=".tmp", dir=final.parent)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=indent, sort_keys=False, ensure_ascii=False, default=_json_default)
        fh.write("\n")
    _atomic_replace(Path(tmp_name), final)


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def write_csv(df, path: str | Path) -> str:
    """Write a DataFrame as canonical CSV (UTF-8, LF, no index) atomically; return its SHA-256."""
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(final.name + ".tmp")
    df.to_csv(tmp, index=False, lineterminator="\n", encoding="utf-8")
    _atomic_replace(tmp, final)
    return sha256_file(final)


def save_npy(path: str | Path, arr: np.ndarray) -> None:
    """Save a NumPy array atomically without pickle."""
    final = Path(path)
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(final.name + ".tmp.npy")
    np.save(tmp, arr, allow_pickle=False)
    _atomic_replace(tmp, final)


def load_npy(path: str | Path, mmap: bool = False) -> np.ndarray:
    return np.load(path, allow_pickle=False, mmap_mode="r" if mmap else None)


def set_global_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and Torch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:  # pragma: no cover - torch is a hard dependency of training only
        pass


def git_commit(cwd: str | Path | None = None) -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def environment_info() -> dict[str, Any]:
    """Python / library / hardware versions for run metadata."""
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    try:
        import faiss

        info["faiss"] = faiss.__version__
    except ImportError:
        pass
    try:
        import pandas

        info["pandas"] = pandas.__version__
    except ImportError:
        pass
    return info


def source_hashes(root: str | Path) -> dict[str, str]:
    """SHA-256 of every Python source file under `src/` and `experiments/`."""
    base = Path(root)
    out: dict[str, str] = {}
    for sub in ("src", "experiments"):
        for path in sorted((base / sub).rglob("*.py")):
            out[path.relative_to(base).as_posix()] = sha256_file(path)
    return out


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent
