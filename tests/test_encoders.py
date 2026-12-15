"""Batching, pooling, encoder factory, shapes, padding invariance, Transformer masking."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data.dataset import collate_pairs, pad_sequences
from src.encoders.factory import build_encoder
from src.encoders.pooling import pool
from tests.conftest import make_batch

ALL = [("bow", "mean")] + [(k, p) for k in ("rnn", "lstm", "gru", "transformer") for p in ("mean", "last", "max")]


def cfg(kind, pooling="mean", **extra):
    return {"encoder": {"type": kind, "pooling": pooling, **extra}, "text": {"max_length": 64}}


def test_pad_and_collate_contract():
    ids, mask = pad_sequences([np.array([5, 6, 7]), np.array([8])])
    assert ids.dtype == torch.long and mask.dtype == torch.bool
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0]] and mask.tolist() == [[True] * 3, [True, False, False]]
    assert mask.sum(1).tolist() == [3, 1]
    with pytest.raises(ValueError, match="All-padding"):
        pad_sequences([np.array([1]), np.array([], dtype=np.int64)])
    b = collate_pairs([(np.array([2, 3]), np.array([4]), 1.0), (np.array([5]), np.array([6, 7, 8]), 0.0)])
    assert b["labels"].dtype == torch.float32 and b["labels"].shape == (2,)
    assert b["ids1"].shape == (2, 2) and b["ids2"].shape == (2, 3)


def test_pooling_hand_computed():
    h = torch.tensor([[[1.0, -5.0], [3.0, -1.0], [100.0, 100.0]]])
    mask = torch.tensor([[True, True, False]])
    assert pool(h, mask, "mean").tolist() == [[2.0, -3.0]]
    assert pool(h, mask, "max").tolist() == [[3.0, -1.0]]            # negative values, padding ignored
    assert pool(h, mask, "last").tolist() == [[3.0, -1.0]]
    with pytest.raises(ValueError, match="all-padding"):
        pool(h, torch.zeros(1, 3, dtype=torch.bool), "mean")
    with pytest.raises(ValueError, match="unsupported"):
        pool(h, mask, "median")


@pytest.mark.parametrize("kind,pooling", ALL)
def test_factory_shapes_frozen_glove_and_padding_invariance(kind, pooling, table):
    torch.manual_seed(0)
    model = build_encoder(cfg(kind, pooling), table).eval()
    assert model.output_dim == (300 if kind == "bow" else 256)
    assert not model.embedding.weight.requires_grad
    seqs = [[3, 4, 5, 6], [7], [8, 9, 10, 11, 12, 13, 14]]
    ids, mask = make_batch(seqs)
    with torch.no_grad():
        z = model(ids, mask)
        assert z.shape == (3, model.output_dim) and torch.isfinite(z).all()
        for i, s in enumerate(seqs):  # alone (B=1, no padding) == inside padded batch
            alone = model(*make_batch([s]))
            torch.testing.assert_close(alone[0], z[i], atol=1e-5, rtol=1e-4)


def test_factory_rejects_invalid(table):
    with pytest.raises(ValueError, match="mean pooling only"):
        build_encoder(cfg("bow", "last"), table)
    with pytest.raises(ValueError, match="Unsupported encoder.type"):
        build_encoder(cfg("bert"), table)
    with pytest.raises(ValueError, match="contradicts the inferred"):
        build_encoder(cfg("lstm", output_dim=300), table)
    with pytest.raises(ValueError, match="contradicts embedding table"):
        build_encoder(cfg("gru", word_embedding_dim=100), table)
    with pytest.raises(ValueError, match="does not support pooling"):
        build_encoder(cfg("lstm", "attention"), table)


def test_bow_order_invariant(table):
    model = build_encoder(cfg("bow"), table)
    a = model(*make_batch([[3, 4, 5, 1]]))
    b = model(*make_batch([[1, 5, 3, 4]]))
    torch.testing.assert_close(a, b)


def test_transformer_mask_polarity_positions_and_no_causal_mask(table):
    torch.manual_seed(0)
    model = build_encoder(cfg("transformer"), table).eval()
    ids, mask = make_batch([[3, 4, 5], [6, 7]])
    with torch.no_grad():
        base = model(ids, mask)
        ids2 = ids.clone(); ids2[1, 2] = 9                    # change a PAD position's token id
        torch.testing.assert_close(model(ids2, mask), base)  # masked positions are ignored
        # Positional encoding makes order matter (unlike BoW).
        assert not torch.allclose(model(*make_batch([[3, 4, 5]])), model(*make_batch([[5, 4, 3]])))
        # Bidirectional attention: first-token state depends on a later token.
        first = build_encoder(cfg("transformer", "max"), table).eval()
        m1 = model.transformer(model.projection(model.embedding(torch.tensor([[3, 4, 5]]))), src_key_padding_mask=torch.zeros(1, 3, dtype=torch.bool))
        m2 = model.transformer(model.projection(model.embedding(torch.tensor([[3, 4, 9]]))), src_key_padding_mask=torch.zeros(1, 3, dtype=torch.bool))
        assert not torch.allclose(m1[0, 0], m2[0, 0])
        del first
    model.train()
    out = model(ids, mask).sum()
    out.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert model.embedding.weight.grad is None


def test_inference_adapter_order_empty_and_rejects_blank(smoke_env):
    from src.data.glove import load_table
    from src.data.tokenizer import Tokenizer
    from src.encoders.inference import Encoder

    vdir = smoke_env["root"] / "processed" / "vocab"
    tok, tab = Tokenizer.load(vdir), load_table(vdir)
    enc = Encoder(build_encoder(cfg("gru"), tab), tok, batch_size=2)
    assert enc.encode([]).shape == (0, 256)
    texts = ["what is w1 ?", "how", "why should i do w2 w3 w4 w5 ?"]
    full = enc.encode(texts)
    assert full.dtype == np.float32 and full.flags["C_CONTIGUOUS"]
    for i, t in enumerate(texts):
        np.testing.assert_allclose(enc.encode([t])[0], full[i], atol=1e-5)
    enc.model.train()
    enc.encode(texts[:1])
    assert enc.model.training                    # previous train/eval state restored
    enc.model.eval()
    enc.encode(texts[:1])
    assert not enc.model.training
    with pytest.raises(ValueError, match="blank"):
        enc.encode(["   "])
    with pytest.raises(TypeError):
        enc.encode([3])
