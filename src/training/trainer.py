"""Shared Siamese training loop for every neural encoder variant.

One loop for RNN/LSTM/GRU/Transformer (and pooling variants): AdamW on trainable
parameters, margin contrastive loss, gradient clipping, validation semantic Recall@10
(exact cosine, fixed dev corpus, validation queries only) after every epoch, early
stopping, atomic best/latest checkpoints, resumable wall-clock budget that counts
training + validation + checkpoint time. BoW is deterministic and only gets a
reference "checkpoint" plus a validation measurement.

Final status: complete | budget_limited | failed | incomplete.
"""

from __future__ import annotations

import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, RandomSampler

from src.config import Paths, save_resolved, variant_name
from src.data.dataset import PairDataset, collate_pairs
from src.data.glove import load_table
from src.data.tokenizer import Tokenizer
from src.encoders.factory import build_encoder
from src.encoders.inference import (
    FORMAT_VERSION,
    Encoder,
    bow_checkpoint_id,
    read_checkpoint,
    save_checkpoint,
    state_fingerprint,
    vocab_fingerprints,
)
from src.evaluation.encoder_eval import EvalData, evaluate
from src.training.loss import contrastive_loss
from src.training.siamese import SiameseEncoder
from src.utils import environment_info, git_commit, read_json, set_global_seed, source_hashes, write_json

log = logging.getLogger(__name__)

FINAL_STATUSES = ("complete", "budget_limited", "deterministic")


class TrainingError(RuntimeError):
    pass


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise TrainingError("CUDA requested but torch.cuda.is_available() is False.")
    return dev


def _split_identity(paths: Paths) -> dict[str, Any]:
    manifest = read_json(paths.processed / "split_manifest.json")
    fp = manifest["fingerprints"]
    return {
        "query_split_id": fp["query_split_id"],
        "corpus_id_set_id": fp["corpus_id_set_id"],
        "source": manifest.get("source", "qqp"),
    }


def _rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {"torch_cpu": torch.get_rng_state(), "python": list(random.getstate()[1])}
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _base_payload(cfg: dict[str, Any], variant: str, seed: int, model, fingerprints: dict[str, Any], vocab_dir: tuple[Path, Path]) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "variant": variant,
        "encoder_type": model.family,
        "pooling": model.pooling,
        "output_dim": int(model.output_dim),
        "seed": int(seed),
        "config": cfg,
        "fingerprints": fingerprints,
        "vocab_dir": vocab_dir[0].as_posix(),
        "vocab_dir_relative": vocab_dir[1].as_posix(),
    }


def train_variant(
    cfg: dict[str, Any],
    root: str | Path = ".",
    device: str = "auto",
    *,
    clock: Callable[[], float] = time.monotonic,
    replace: bool = False,
    eval_data: EvalData | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    """Train (or resume / reference) one variant for `cfg['seed']`; return run metadata."""
    paths = Paths(cfg, root)
    variant = variant_name(cfg)
    seed = int(cfg["seed"])
    run_dir = paths.run_dir(variant, seed)
    meta_path = run_dir / "run_meta.json"
    dev = resolve_device(device)
    tcfg = cfg.get("training", {})
    ecfg = cfg.get("evaluation", {})
    corpus_size = int(cfg.get("data", {}).get("corpus_size", 100_000))
    threads = int(ecfg.get("cpu_threads", 1))
    infer_bs = int(ecfg.get("inference_batch_size", 256))

    if meta_path.exists() and not replace:
        prior = read_json(meta_path)
        if prior.get("status") in FINAL_STATUSES and (run_dir / "best.pt").exists():
            log.info("%s seed %d already finished (%s); keeping it.", variant, seed, prior["status"])
            return prior

    run_dir.mkdir(parents=True, exist_ok=True)
    save_resolved(cfg, run_dir / "resolved_config.yaml")
    set_global_seed(seed)
    table = load_table(paths.vocab)
    tokenizer = Tokenizer.load(paths.vocab)
    model = build_encoder(cfg, table)  # built right after seeding: identical init within a seed
    fingerprints = {**vocab_fingerprints(paths.vocab), **_split_identity(paths)}
    data = eval_data or EvalData.load(paths.artifacts, paths.vocab)
    try:
        vocab_rel = (paths.vocab.resolve(), paths.vocab.resolve().relative_to(Path(root).resolve()))
    except ValueError:
        vocab_rel = (paths.vocab.resolve(), paths.vocab.resolve())

    meta: dict[str, Any] = {
        "variant": variant,
        "encoder_type": model.family,
        "pooling": model.pooling,
        "seed": seed,
        "device": str(dev),
        "parameter_counts": model.parameter_counts(),
        "environment": environment_info(),
        "git_commit": git_commit(root),
        "source_sha256": source_hashes(root),
        "fingerprints": fingerprints,
        "corpus_size_for_validation": corpus_size,
        "budget_minutes": float(tcfg.get("gpu_budget_minutes_per_seed", 40)),
    }

    # ---- BoW: deterministic baseline, no optimizer ---------------------------
    if model.family == "bow":
        encoder = Encoder(model, tokenizer, device=dev, batch_size=infer_bs)
        res = evaluate(encoder, data, "validation", corpus_size, threads=threads, progress=progress)
        payload = _base_payload(cfg, variant, seed, model, fingerprints, vocab_rel)
        payload.update(model_state={}, checkpoint_id=bow_checkpoint_id(fingerprints), best_score=res["recall_at_k"], epoch=0)
        save_checkpoint(run_dir / "best.pt", payload)
        meta.update(
            status="deterministic",
            checkpoint_id=payload["checkpoint_id"],
            best_validation_recall_at_10=res["recall_at_k"],
            validation_norm_stats=res["corpus_norm_stats"],
            train_seconds=0.0,
        )
        write_json(meta_path, meta)
        return meta

    # ---- Neural training -----------------------------------------------------
    proc_pairs = pd.read_csv(paths.processed / "train_pairs.csv", dtype=np.int64)
    dataset = PairDataset(proc_pairs, data.cache)
    meta["train_pairs"] = len(dataset)
    meta["train_label_balance"] = {"positive": int(dataset.labels.sum()), "negative": int((dataset.labels == 0).sum())}

    model.to(dev)
    siamese = SiameseEncoder(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if str(tcfg.get("optimizer", "adamw")).lower() != "adamw":
        raise TrainingError("Only optimizer: adamw is supported.")
    optimizer = torch.optim.AdamW(
        trainable, lr=float(tcfg.get("learning_rate", 1e-3)), weight_decay=float(tcfg.get("weight_decay", 1e-4))
    )
    margin = float(tcfg.get("margin", 1.0))
    clip = float(tcfg.get("gradient_clip_norm", 1.0))
    max_epochs = int(tcfg.get("max_epochs", 10))
    patience = int(tcfg.get("patience", 2))
    batch_size = int(tcfg.get("batch_size", 128))
    budget_s = float(tcfg.get("gpu_budget_minutes_per_seed", 40)) * 60.0
    reserve_factor = float(tcfg.get("validation_reserve_factor", 1.5))
    max_steps_per_epoch = tcfg.get("max_steps_per_epoch")
    use_amp = bool(tcfg.get("mixed_precision", False)) and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    state = {"epoch": 0, "global_step": 0, "elapsed": 0.0, "best_score": -math.inf, "best_epoch": None, "bad_epochs": 0, "history": [], "val_seconds": None}
    latest = run_dir / "latest.pt"
    if latest.exists() and not replace:
        ckpt = read_checkpoint(latest, map_location="cpu")
        if ckpt["fingerprints"] != fingerprints or ckpt["variant"] != variant:
            raise TrainingError(f"{latest} belongs to a different variant/vocab/split; use --replace.")
        model.load_state_dict(ckpt["model_state"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        state.update(ckpt["train_state"])
        _restore_rng(ckpt["rng"])
        log.info("resuming %s seed %d from epoch %d (%.0fs used)", variant, seed, state["epoch"], state["elapsed"])
    elif replace:
        for f in ("best.pt", "latest.pt", "train_log.jsonl"):
            (run_dir / f).unlink(missing_ok=True)

    session_start = clock()
    elapsed0 = float(state["elapsed"])

    def elapsed() -> float:
        return elapsed0 + (clock() - session_start)

    def validate_and_checkpoint(epoch: int, train_loss: float | None, steps: int, epoch_seconds: float) -> bool:
        """Validate, update best/patience, save checkpoints. Returns True if improved."""
        v0 = clock()
        encoder = Encoder(model, tokenizer, device=dev, batch_size=infer_bs)
        res = evaluate(encoder, data, "validation", corpus_size, threads=threads)
        val_s = clock() - v0
        score = float(res["recall_at_k"])
        improved = score > state["best_score"]  # ties keep the earlier checkpoint
        if improved:
            state["best_score"] = score
            state["best_epoch"] = epoch
            state["bad_epochs"] = 0
        elif epoch > 0:
            state["bad_epochs"] += 1
        record = {
            "epoch": epoch,
            "global_step": state["global_step"],
            "train_loss": train_loss,
            "steps": steps,
            "examples_per_second": (steps * batch_size / epoch_seconds) if epoch_seconds > 0 and steps else None,
            "validation_recall_at_10": score,
            "validation_seconds": val_s,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": elapsed(),
            "norm_stats": res["corpus_norm_stats"],
            "improved": improved,
        }
        if dev.type == "cuda":
            record["gpu_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated(dev))
        state["history"].append(record)
        with (run_dir / "train_log.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record) + "\n")
        model_state = model.trainable_state_dict()
        if improved:
            payload = _base_payload(cfg, variant, seed, model, fingerprints, vocab_rel)
            payload.update(model_state=model_state, checkpoint_id=state_fingerprint(model_state),
                           best_score=score, epoch=epoch, global_step=state["global_step"])
            save_checkpoint(run_dir / "best.pt", payload)
        state["elapsed"] = elapsed()
        latest_payload = _base_payload(cfg, variant, seed, model, fingerprints, vocab_rel)
        latest_payload.update(
            model_state=model_state, optimizer_state=optimizer.state_dict(),
            train_state={k: v for k, v in state.items()}, rng=_rng_state(),
        )
        save_checkpoint(latest, latest_payload)
        # Reserve estimate covers validation + logging + checkpoint writing.
        state["val_seconds"] = clock() - v0
        log.info("%s seed %d epoch %d: loss=%s val R@10=%.4f%s", variant, seed, epoch,
                 f"{train_loss:.4f}" if train_loss is not None else "-", score, " *" if improved else "")
        return improved

    status = "incomplete"
    try:
        if state["epoch"] == 0 and not state["history"]:
            validate_and_checkpoint(0, None, 0, 0.0)  # untrained reference + validation-time estimate

        budget_hit = False
        while state["epoch"] < max_epochs and state["bad_epochs"] < patience and not budget_hit:
            epoch = state["epoch"] + 1
            gen = torch.Generator().manual_seed(seed * 1000 + epoch)  # same order across variants
            loader = DataLoader(
                dataset, batch_size=batch_size, sampler=RandomSampler(dataset, generator=gen),
                collate_fn=collate_pairs, num_workers=int(tcfg.get("num_workers", 0)), drop_last=False,
            )
            model.train()
            e0 = clock()
            loss_sum, n_seen, steps = 0.0, 0, 0
            reserve = reserve_factor * float(state["val_seconds"] or 0.0)
            iterator = loader
            if progress:
                from tqdm import tqdm

                iterator = tqdm(loader, desc=f"{variant} s{seed} e{epoch}", leave=False)
            for batch in iterator:
                if elapsed() + reserve >= budget_s:
                    budget_hit = True
                    break
                b = {k: v.to(dev, non_blocking=True) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=dev.type, enabled=use_amp):
                    z1, z2 = siamese(b["ids1"], b["mask1"], b["ids2"], b["mask2"])
                loss = contrastive_loss(z1, z2, b["labels"], margin=margin)
                if not torch.isfinite(loss):
                    raise TrainingError(
                        f"Non-finite loss at epoch {epoch} step {steps}: z1 finite={bool(torch.isfinite(z1).all())}, "
                        f"z2 finite={bool(torch.isfinite(z2).all())}; lower learning_rate or check inputs."
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(trainable, clip)
                if not torch.isfinite(grad_norm):
                    raise TrainingError(f"Non-finite gradient norm at epoch {epoch} step {steps}.")
                scaler.step(optimizer)
                scaler.update()
                bs = int(b["labels"].shape[0])
                loss_sum += float(loss.detach()) * bs
                n_seen += bs
                steps += 1
                state["global_step"] += 1
                if max_steps_per_epoch is not None and steps >= int(max_steps_per_epoch):
                    break
            epoch_seconds = clock() - e0
            if steps == 0:
                break
            # Validate only if the measured validation+checkpoint cost still fits the budget.
            if elapsed() + float(state["val_seconds"] or 0.0) > budget_s:
                budget_hit = True
                state["epoch"] = epoch
                break
            state["epoch"] = epoch
            validate_and_checkpoint(epoch, loss_sum / max(n_seen, 1), steps, epoch_seconds)

        if not (run_dir / "best.pt").exists():
            status = "incomplete"
        elif budget_hit:
            status = "budget_limited"
        else:
            status = "complete"
    except Exception as exc:
        status = "failed"
        meta["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        meta.update(
            status=status,
            epochs_completed=state["epoch"],
            global_steps=state["global_step"],
            best_validation_recall_at_10=None if state["best_score"] == -math.inf else state["best_score"],
            best_epoch=state["best_epoch"],
            train_seconds=elapsed(),
            budget_seconds=budget_s,
            stop_reason=(
                "budget" if status == "budget_limited"
                else "patience" if state["bad_epochs"] >= patience
                else "max_epochs" if state["epoch"] >= max_epochs
                else status
            ),
        )
        if (run_dir / "best.pt").exists():
            meta["checkpoint_id"] = read_checkpoint(run_dir / "best.pt").get("checkpoint_id")
        write_json(meta_path, meta)
    return meta
