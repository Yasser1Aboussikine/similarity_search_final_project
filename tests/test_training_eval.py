"""Loss, Siamese sharing, training loop (budget/resume), checkpoints, recall, exact search."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from src.encoders.factory import build_encoder
from src.evaluation.encoder_eval import exact_cosine_search, semantic_recall_at_k
from src.training.loss import contrastive_loss
from src.training.siamese import SiameseEncoder
from tests.conftest import make_batch


def test_contrastive_loss_reference_values():
    z1 = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
    z2 = torch.tensor([[0.5, 0.0], [0.25, 0.0]])
    torch.testing.assert_close(contrastive_loss(z1, z2, torch.tensor([1.0, 0.0])), torch.tensor(0.40625))
    same = torch.tensor([[1.0, 2.0]])
    assert contrastive_loss(same, same, torch.tensor([1.0])).item() == 0.0              # identical positive
    assert contrastive_loss(torch.zeros(1, 2), torch.tensor([[3.0, 0.0]]), torch.tensor([0.0])).item() == 0.0  # far negative
    assert contrastive_loss(torch.zeros(1, 2), torch.tensor([[0.1, 0.0]]), torch.tensor([0.0])).item() > 0      # close negative
    assert contrastive_loss(torch.zeros(1, 2), torch.tensor([[0.1, 0.0]]), torch.tensor([1.0])).item() == pytest.approx(0.01)


def test_siamese_shares_parameters_and_gradients(table):
    torch.manual_seed(0)
    enc = build_encoder({"encoder": {"type": "lstm"}}, table)
    model = SiameseEncoder(enc)
    calls = []
    enc.register_forward_hook(lambda m, i, o: calls.append(id(m)))
    ids1, m1 = make_batch([[3, 4], [5]])
    ids2, m2 = make_batch([[6], [7, 8, 9]])
    z1, z2 = model(ids1, m1, ids2, m2)
    assert len(set(calls)) == 1 and len(calls) == 2
    contrastive_loss(z1, z2, torch.tensor([1.0, 0.0])).backward()
    assert all(p.grad is not None for p in enc.recurrent.parameters())
    assert enc.embedding.weight.grad is None


def test_tiny_dataset_loss_decreases(table):
    torch.manual_seed(0)
    enc = build_encoder({"encoder": {"type": "gru"}}, table)
    model = SiameseEncoder(enc)
    opt = torch.optim.AdamW([p for p in enc.parameters() if p.requires_grad], lr=1e-2)
    ids1, m1 = make_batch([[3, 4, 5], [10, 11], [20, 21, 22], [30]])
    ids2, m2 = make_batch([[3, 4], [40, 41], [20, 22], [45, 46]])
    y = torch.tensor([1.0, 0.0, 1.0, 0.0])
    losses = []
    for _ in range(60):
        opt.zero_grad()
        loss = contrastive_loss(*model(ids1, m1, ids2, m2), y)
        loss.backward(); opt.step(); losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_trainer_status_checkpoints_and_reload(trained_env):
    from src.encoders.inference import load_encoder
    from src.evaluation.encoder_eval import EvalData, encode_ids

    root = trained_env["root"]
    meta = trained_env["metas"]["lstm"]
    assert meta["status"] == "complete" and meta["best_validation_recall_at_10"] is not None
    assert meta["parameter_counts"]["frozen_embedding"] > 0
    assert trained_env["metas"]["bow"]["status"] == "deterministic"
    log = [json.loads(l) for l in (root / "checkpoints" / "lstm" / "seed_42" / "train_log.jsonl").read_text().splitlines()]
    assert log[0]["epoch"] == 0 and all("validation_recall_at_10" in r for r in log)
    best = max(r["validation_recall_at_10"] for r in log)
    assert meta["best_validation_recall_at_10"] == pytest.approx(best)
    data = EvalData.load(root / "artifacts", root / "processed" / "vocab")
    ids = data.query_ids("validation")[:6]
    a = encode_ids(load_encoder(root / "checkpoints" / "lstm" / "seed_42"), data.cache, ids)
    b = encode_ids(load_encoder(root / "checkpoints" / "lstm" / "seed_42" / "best.pt"), data.cache, ids)
    np.testing.assert_array_equal(a, b)


def test_checkpoint_rejects_incompatible_vocab(trained_env, tmp_path):
    import shutil

    from src.encoders.inference import load_encoder

    vdir = trained_env["root"] / "processed" / "vocab"
    other = tmp_path / "vocab"
    shutil.copytree(vdir, other)
    vocab = json.loads((other / "vocab.json").read_text(encoding="utf-8"))
    (other / "vocab.json").write_text(json.dumps(vocab[:2] + vocab[3:] + [vocab[2]]), encoding="utf-8")
    with pytest.raises(ValueError, match="different vocab_sha256"):
        load_encoder(trained_env["root"] / "checkpoints" / "lstm" / "seed_42", vocab_dir=other)


def test_budget_limit_and_resume_with_fake_clock(smoke_env, variant_cfg):
    from src.training.trainer import train_variant

    t = {"now": 0.0}

    def clock():
        t["now"] += 5.0  # every clock read advances 5 "seconds"
        return t["now"]

    cfg = variant_cfg("gru", seed=7, extra=["training.gpu_budget_minutes_per_seed=1", "training.max_epochs=50", "training.max_steps_per_epoch=3", "training.patience=100"])
    meta = train_variant(cfg, smoke_env["root"], device="cpu", clock=clock)
    assert meta["status"] == "budget_limited" and meta["stop_reason"] == "budget"
    # Each fake clock read costs 5 s; allow the reads made while finalizing metadata.
    assert meta["train_seconds"] <= 60.0 + 15.0
    # Resume does not reset the accumulated budget; finished runs are preserved.
    again = train_variant(cfg, smoke_env["root"], device="cpu", clock=clock)
    assert again["status"] == "budget_limited" and again["epochs_completed"] == meta["epochs_completed"]


def test_resume_continues_from_latest(smoke_env, variant_cfg):
    from src.training.trainer import train_variant
    from src.utils import read_json, write_json

    cfg1 = variant_cfg("rnn", seed=11, extra=["training.max_epochs=1"])
    m1 = train_variant(cfg1, smoke_env["root"], device="cpu")
    run = smoke_env["root"] / "checkpoints" / "rnn" / "seed_11"
    meta = read_json(run / "run_meta.json"); meta["status"] = "incomplete"; write_json(run / "run_meta.json", meta)
    cfg2 = variant_cfg("rnn", seed=11, extra=["training.max_epochs=2"])
    m2 = train_variant(cfg2, smoke_env["root"], device="cpu")
    assert m1["epochs_completed"] == 1 and m2["epochs_completed"] == 2
    assert m2["global_steps"] > m1["global_steps"]


def test_semantic_recall_rules():
    gt = {"1": [11, 22], "2": [33], "3": []}
    r, per = semantic_recall_at_k(np.array([1]), np.array([[11, 99, -1]]), gt)
    assert r == 0.5
    r, _ = semantic_recall_at_k(np.array([1]), np.array([[11, 11, 11]]), gt)            # duplicates cannot inflate
    assert r == 0.5
    r, per = semantic_recall_at_k(np.array([1, 2]), np.array([[22, 11], [5, 6]]), gt)
    assert per.tolist() == [1.0, 0.0] and r == 0.5
    with pytest.raises(ValueError, match="invalid relevance"):
        semantic_recall_at_k(np.array([3]), np.array([[1]]), gt)
    with pytest.raises(ValueError, match="alignment"):
        semantic_recall_at_k(np.array([1, 2]), np.array([[1]]), gt)


def test_exact_cosine_search_ids_ties_and_validation():
    corpus = np.array([[1, 0], [0, 1], [2, 0], [1, 1]], dtype=np.float32)
    ids = np.array([900, 30, 500, 7], dtype=np.int64)
    snapshot = corpus.copy()
    out_ids, out_scores = exact_cosine_search(corpus, ids, np.array([[3, 0]], dtype=np.float32), k=3)
    assert out_ids.tolist() == [[500, 900, 7]]                                          # tie 1.0 -> ascending ID
    np.testing.assert_allclose(out_scores[0], [1.0, 1.0, np.sqrt(0.5)], rtol=1e-6)
    np.testing.assert_array_equal(corpus, snapshot)                                     # raw arrays unchanged
    small_ids, small_scores = exact_cosine_search(corpus[:2], ids[:2], np.array([[1, 0]], dtype=np.float32), k=4)
    assert small_ids[0, 2:].tolist() == [-1, -1] and np.isnan(small_scores[0, 2:]).all()
    with pytest.raises(ValueError, match="inside the indexed corpus"):
        exact_cosine_search(corpus, ids, corpus[:1], k=2, query_ids=np.array([900], dtype=np.int64))
    bad = corpus.copy(); bad[1] = 0
    with pytest.raises(ValueError, match="near-zero"):
        exact_cosine_search(bad, ids, corpus[:1], k=2)
