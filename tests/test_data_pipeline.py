"""Cleaning, splits, tokenizer, vocabulary and GloVe table."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.preprocess import CleaningError, clean_qqp, clean_text
from src.data.split import SplitError, build_splits, connected_components, select_queries
from src.data.tokenizer import PAD_ID, UNK_ID, Tokenizer, tokenize


def _write_qqp(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "qid1", "qid2", "question1", "question2", "is_duplicate"])
        w.writerows(rows)


ROWS = [
    [0, 10, 20, "How do I learn Python?", "What is the best way to learn Python?", 1],
    [1, 10, 20, "How do I learn Python?", "What is the best way to learn Python?", 1],   # repeated
    [2, 20, 10, "What is the best way to learn Python?", "How do I learn Python?", 1],   # reversed
    [3, 30, 10, "how do i  learn python?", "How do I learn Python?", 1],                 # same text, other ID (self pair after merge)
    [4, 40, 50, "Is it cold?", "Is it hot?", 0],
    [5, 40, 50, "Is it cold?", "Is it hot?", 1],                                          # conflicting labels
    [6, 60, 70, "Missing other side", "", 0],                                             # missing text
    [7, 80, 90, "Why not?", "Why?", 0],
]


def test_cleaning_dedup_mapping_conflicts_and_no_dangling(tmp_path):
    _write_qqp(tmp_path / "q.csv", ROWS)
    rep = clean_qqp(tmp_path / "q.csv", tmp_path / "out")
    pairs = pd.read_csv(tmp_path / "out" / "pairs.csv")
    questions = pd.read_csv(tmp_path / "out" / "questions.csv")
    mapping = pd.read_csv(tmp_path / "out" / "qid_mapping.csv")
    assert rep["invalid_rows"]["empty_text"] == 1
    assert mapping.set_index("original_qid").loc[30, "canonical_qid"] == 10          # merged to smallest ID
    assert rep["self_pairs"]["total"] == 1 and rep["self_pairs"]["positive"] == 1
    assert rep["conflicting_label_edges"]["count"] == 1                              # (40,50) audited, dropped
    assert not ((pairs["qid1"] == 40) & (pairs["qid2"] == 50)).any()
    assert rep["repeated_identical_pair_rows_removed"] == 2                          # repeat + reversed
    assert (pairs["qid1"] < pairs["qid2"]).all()
    assert set(pairs["qid1"]) | set(pairs["qid2"]) <= set(questions["qid"])         # no dangling IDs
    assert "Why not?" in set(questions["text"])                                       # negation preserved


def test_id_reuse_fails_by_default_and_text_identity_resolves(tmp_path):
    rows = ROWS[:1] + [[9, 10, 99, "A totally different question", "Another one", 0]]
    _write_qqp(tmp_path / "q.csv", rows)
    with pytest.raises(CleaningError, match="different texts"):
        clean_qqp(tmp_path / "q.csv", tmp_path / "a", id_conflict_policy="error")
    rep = clean_qqp(tmp_path / "q.csv", tmp_path / "b", id_conflict_policy="text_identity")
    q = pd.read_csv(tmp_path / "b" / "questions.csv")
    assert rep["fresh_ids_assigned"] == 1 and rep["rebound_occurrences"] == 1
    assert q["qid"].is_unique and len(q) == 4
    assert q.set_index("qid").loc[10, "text"] == "How do I learn Python?"


def test_clean_text_unicode_whitespace():
    assert clean_text("  Café \t menu \n") == "Café menu"


def test_connected_components_and_query_selection():
    qids = np.array([1, 2, 3, 4, 5, 6], dtype=np.int64)
    groups = connected_components(qids, np.array([1, 2, 5]), np.array([2, 3, 6]))
    assert groups.tolist() == [1, 1, 1, 4, 5, 5]
    adj = {1: [2], 2: [1, 3], 3: [2], 5: [6], 6: [5]}
    chosen, reserved = select_queries(np.array([1, 2, 3, 5, 6]), adj, 10, np.random.default_rng(0))
    assert not set(chosen) & reserved
    for q in chosen:
        assert set(adj[q]) <= reserved and not set(adj[q]) & set(chosen)


def test_split_invariants_on_fixture(smoke_env):
    m = smoke_env["manifest"]
    assert all(m["checks"].values()), m["checks"]
    root = smoke_env["root"]
    assign = pd.read_csv(root / "processed" / "split_assignments.csv")
    assert (assign.groupby("group_id")["split"].nunique() == 1).all()               # components indivisible
    tp = pd.read_csv(root / "processed" / "train_pairs.csv")
    split_of = assign.set_index("qid")["split"]
    assert (split_of.reindex(tp["qid1"]).to_numpy() == "train").all()
    assert (split_of.reindex(tp["qid2"]).to_numpy() == "train").all()
    subs = {n: np.load(root / "artifacts" / "subsets" / f"corpus_{n}.npy") for n in (200, 600, 1500)}
    assert set(subs[200]) <= set(subs[600]) <= set(subs[1500])
    assert set(tp["qid1"]) | set(tp["qid2"]) <= set(subs[600])
    gt = json.loads((root / "artifacts" / "ground_truth.json").read_text())
    queries = pd.read_csv(root / "artifacts" / "queries.csv")
    assert (queries["split"].value_counts() == 20).all()
    assert not set(queries["qid"]) & set(subs[1500])                                  # queries outside index
    assert all(v and set(v) <= set(subs[200]) for v in gt.values())                   # targets in 10k-analog


def test_split_reproducible_and_infeasible(smoke_env, tmp_path):
    root = smoke_env["root"]
    kw = dict(validation_queries=20, test_queries=20, subset_sizes=[200, 600, 1500], dev_subset_size=600,
              max_group_fraction=0.5, min_train_pairs=50, source="synthetic")
    build_splits(root / "processed", tmp_path / "a", **kw)
    build_splits(root / "processed", tmp_path / "b", **kw)
    for f in ("queries.csv", "corpus.csv", "ground_truth.json", "subsets/corpus_600.npy"):
        assert hashlib.sha256((tmp_path / "a" / f).read_bytes()).digest() == hashlib.sha256((tmp_path / "b" / f).read_bytes()).digest()
    with pytest.raises(SplitError, match="queries selectable"):
        build_splits(root / "processed", tmp_path / "c", **{**kw, "validation_queries": 100_000})
    with pytest.raises(SplitError, match="largest subset"):
        build_splits(root / "processed", tmp_path / "d", **{**kw, "subset_sizes": [200, 600, 10**7]})


def test_tokenizer_contract():
    assert tokenize("Don't   STOP?! Café") == ["do", "n't", "stop", "?", "!", "café"]
    assert tokenize("o’neill 3.5 snake_case") == ["o'neill", "3", ".", "5", "snake_case"]
    # GloVe-style clitics: GloVe has "n't", "'s", "ca", ... but not "can't" or "what's"
    assert tokenize("What's India’s GDP? I'm sure we can't.") == [
        "what", "'s", "india", "'s", "gdp", "?", "i", "'m", "sure", "we", "ca", "n't", "."]
    assert tokenize("you're they've we'll i'd won't") == [
        "you", "'re", "they", "'ve", "we", "'ll", "i", "'d", "wo", "n't"]
    assert tokenize("rock'n'roll students' its") == ["rock'n'roll", "students", "'", "its"]
    tok = Tokenizer(["<PAD>", "<UNK>", "what", "?"], max_length=3)
    ids, n = tok.encode("What what unknownword ? ?")
    assert ids == [2, 2, UNK_ID] and n == 5                                              # truncation + UNK
    assert PAD_ID == 0
    with pytest.raises(ValueError):
        Tokenizer(["<UNK>", "<PAD>"])


def test_vocab_is_train_only_and_table_contract(smoke_env):
    from src.data.glove import load_table, unk_vector

    root = smoke_env["root"]
    vocab = json.loads((root / "processed" / "vocab" / "vocab.json").read_text(encoding="utf-8"))
    table = load_table(root / "processed" / "vocab")
    assert vocab[:2] == ["<PAD>", "<UNK>"] and table.shape == (len(vocab), 300)
    assert np.all(table[0] == 0) and np.linalg.norm(table[1]) > 0
    np.testing.assert_array_equal(table[1], unk_vector())
    assert np.isfinite(table).all()
    # Words appearing only in held-out questions must not be in the vocabulary.
    q = pd.read_csv(root / "processed" / "questions.csv", keep_default_na=False)
    tp = pd.read_csv(root / "processed" / "train_pairs.csv")
    train_ids = set(tp["qid1"]) | set(tp["qid2"])
    train_tokens = {t for txt in q[q["qid"].isin(train_ids)]["text"] for t in tokenize(txt)}
    assert set(vocab[2:]) <= train_tokens


def test_glove_rejects_bad_rows(tmp_path):
    from src.data.glove import stream_glove

    (tmp_path / "g.txt").write_text("a " + " ".join(["0.1"] * 299) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 300"):
        stream_glove(tmp_path / "g.txt", {"a"})
    (tmp_path / "h.txt").write_text("b " + " ".join(["nan"] * 300) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        stream_glove(tmp_path / "h.txt", {"b"})
