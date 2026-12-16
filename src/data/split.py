"""Leakage-safe supervised splits, fixed queries, ground truth and nested subsets.

Pipeline (all randomness from independent child streams of `split_seed`):
    1. Connected components over all canonical questions using positive edges only.
    2. Whole components assigned to train/validation/test (target ~80/10/10 by
       question count) after a seeded shuffle of the sorted component list.
    3. Per held-out split: seeded shuffle of sorted eligible IDs (>=1 direct positive),
       conservative query selection reserving all direct positives as targets.
    4. Ordered corpus sequence: targets (sorted) -> train questions in the order of a
       seeded shuffle of train pairs (pair-aware fill so the 100k development subset
       contains complete labeled pairs) -> remaining train questions (seeded shuffle)
       -> remaining non-query held-out questions (seeded shuffle). Every subset is a
       prefix of this single sequence, so 10k c 100k c 500k.
    5. Training pairs = original labeled pairs with both endpoints in the train
       partition AND in the development subset (default 100k).

Fails loudly (SplitError) instead of shrinking sizes when the protocol is infeasible.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils import id_order_fingerprint, id_set_fingerprint, save_npy, sha256_file, write_csv, write_json

log = logging.getLogger(__name__)

SPLITS = ("train", "validation", "test")
# Child stream indices of SeedSequence(split_seed).spawn(...)
_STREAM_GROUPS, _STREAM_VAL, _STREAM_TEST, _STREAM_TRAIN_PAIRS, _STREAM_TRAIN_REST, _STREAM_HELDOUT = range(6)


class SplitError(ValueError):
    """Protocol infeasible or a split invariant was violated."""


def _rngs(split_seed: int) -> list[np.random.Generator]:
    return [np.random.default_rng(s) for s in np.random.SeedSequence(int(split_seed)).spawn(6)]


def connected_components(qids: np.ndarray, pos_a: np.ndarray, pos_b: np.ndarray) -> np.ndarray:
    """Return a group ID (smallest member qid) for every qid, unioning positive edges only."""
    n = qids.shape[0]
    ia = np.searchsorted(qids, pos_a)
    ib = np.searchsorted(qids, pos_b)
    if n and ((ia >= n).any() or (ib >= n).any() or (qids[ia] != pos_a).any() or (qids[ib] != pos_b).any()):
        raise SplitError("Positive edge references an unknown question ID.")
    parent = np.arange(n, dtype=np.int64)

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b in zip(ia.tolist(), ib.tolist()):
        ra, rb = find(a), find(b)
        if ra != rb:
            # Union by smaller index keeps the root at the smallest qid position.
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb
    roots = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    return qids[roots]


def assign_groups(
    group_ids: np.ndarray,
    ratios: tuple[float, float, float],
    rng: np.random.Generator,
) -> dict[int, str]:
    """Assign whole groups to splits, greedily filling the largest remaining deficit."""
    uniq, sizes = np.unique(group_ids, return_counts=True)  # sorted by group id
    order = rng.permutation(uniq.shape[0])
    total = float(group_ids.shape[0])
    targets = np.asarray(ratios, dtype=np.float64) / float(sum(ratios)) * total
    counts = np.zeros(3, dtype=np.float64)
    out: dict[int, str] = {}
    for idx in order.tolist():
        deficit = targets - counts
        s = int(np.argmax(deficit))  # ties resolved by split order train < validation < test
        out[int(uniq[idx])] = SPLITS[s]
        counts[s] += sizes[idx]
    return out


def select_queries(
    eligible: np.ndarray,
    adjacency: dict[int, list[int]],
    n_queries: int,
    rng: np.random.Generator,
) -> tuple[list[int], set[int]]:
    """Conservative query selection reserving all direct positives as targets."""
    candidates = np.sort(np.asarray(eligible, dtype=np.int64))
    order = candidates[rng.permutation(candidates.shape[0])]
    selected: list[int] = []
    selected_set: set[int] = set()
    reserved: set[int] = set()
    for cand in order.tolist():
        if len(selected) >= n_queries:
            break
        if cand in reserved:
            continue
        neighbors = adjacency.get(cand, [])
        if not neighbors or any(nb in selected_set for nb in neighbors):
            continue
        selected.append(cand)
        selected_set.add(cand)
        reserved.update(neighbors)
    return selected, reserved


def build_splits(
    processed_dir: str | Path,
    artifacts_dir: str | Path,
    *,
    split_seed: int = 42,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    validation_queries: int = 1000,
    test_queries: int = 1000,
    subset_sizes: list[int] | tuple[int, ...] = (10_000, 100_000, 500_000),
    dev_subset_size: int = 100_000,
    max_group_fraction: float = 0.05,
    min_train_pairs: int = 10_000,
    source: str = "qqp",
) -> dict[str, Any]:
    """Create split assignments, queries, ground truth, subsets and shared artifacts."""
    proc = Path(processed_dir)
    art = Path(artifacts_dir)
    sizes = sorted(int(s) for s in subset_sizes)
    if dev_subset_size not in sizes:
        raise SplitError(f"Development subset {dev_subset_size} must be one of subset_sizes {sizes}.")

    questions = pd.read_csv(proc / "questions.csv", dtype={"qid": np.int64, "text": str}, keep_default_na=False)
    pairs = pd.read_csv(proc / "pairs.csv", dtype=np.int64)
    qids = questions["qid"].to_numpy(dtype=np.int64)
    if not np.all(qids[1:] > qids[:-1]):
        raise SplitError("questions.csv must be sorted by unique qid.")
    known = pd.Index(qids)
    if not (known.get_indexer(pairs["qid1"]) >= 0).all() or not (known.get_indexer(pairs["qid2"]) >= 0).all():
        raise SplitError("pairs.csv references IDs missing from questions.csv.")
    if pairs.duplicated(["qid1", "qid2"]).any():
        raise SplitError("pairs.csv contains repeated or contradictory edges.")

    rngs = _rngs(split_seed)
    pos = pairs.loc[pairs["is_duplicate"] == 1]
    pos_a = pos["qid1"].to_numpy(dtype=np.int64)
    pos_b = pos["qid2"].to_numpy(dtype=np.int64)

    # 1-2. Components and group assignment.
    group_of = connected_components(qids, pos_a, pos_b)
    gsizes = pd.Series(group_of).value_counts()
    largest = gsizes.head(10)
    if largest.iloc[0] > max_group_fraction * len(qids):
        raise SplitError(
            f"Largest positive component has {int(largest.iloc[0])} questions "
            f"(> {max_group_fraction:.0%} of corpus); refusing to split it silently."
        )
    group_split = assign_groups(group_of, ratios, rngs[_STREAM_GROUPS])
    split_of = np.array([group_split[int(g)] for g in group_of], dtype=object)
    assignments = pd.DataFrame({"qid": qids, "group_id": group_of, "split": split_of})
    split_lookup = pd.Series(split_of, index=qids)

    s1 = split_lookup.reindex(pairs["qid1"].to_numpy()).to_numpy()
    s2 = split_lookup.reindex(pairs["qid2"].to_numpy()).to_numpy()
    if (s1[pairs["is_duplicate"].to_numpy() == 1] != s2[pairs["is_duplicate"].to_numpy() == 1]).any():
        raise SplitError("A positive edge crosses supervised partitions (component split).")

    # Negative edges inside positive components (potential label noise; kept).
    g1 = pd.Series(group_of, index=qids).reindex(pairs["qid1"].to_numpy()).to_numpy()
    g2 = pd.Series(group_of, index=qids).reindex(pairs["qid2"].to_numpy()).to_numpy()
    neg_in_component = int(((pairs["is_duplicate"].to_numpy() == 0) & (g1 == g2)).sum())

    # 3. Query selection per held-out split.
    adjacency: dict[int, list[int]] = {}
    for a, b in zip(pos_a.tolist(), pos_b.tolist()):
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    for k in adjacency:
        adjacency[k] = sorted(set(adjacency[k]))

    queries_by_split: dict[str, list[int]] = {}
    targets: set[int] = set()
    for split, n_q, stream in (("validation", validation_queries, _STREAM_VAL), ("test", test_queries, _STREAM_TEST)):
        in_split = qids[split_of == split]
        eligible = np.array([q for q in in_split.tolist() if q in adjacency], dtype=np.int64)
        chosen, reserved = select_queries(eligible, adjacency, n_q, rngs[stream])
        if len(chosen) < n_q:
            raise SplitError(
                f"Only {len(chosen)} {split} queries selectable (need {n_q}); "
                f"{eligible.size} eligible IDs in the {split} partition."
            )
        queries_by_split[split] = sorted(chosen)
        targets |= reserved
    all_queries = set(queries_by_split["validation"]) | set(queries_by_split["test"])
    if all_queries & targets:
        raise SplitError("Query and target sets overlap.")
    if set(queries_by_split["validation"]) & set(queries_by_split["test"]):
        raise SplitError("Validation and test queries overlap.")
    ground_truth = {q: adjacency[q] for q in sorted(all_queries)}

    if len(targets) > sizes[0]:
        raise SplitError(f"Target union ({len(targets)}) exceeds the smallest subset ({sizes[0]}).")

    # 4. Ordered corpus sequence (prefix-nested subsets).
    target_arr = np.array(sorted(targets), dtype=np.int64)
    in_seq: set[int] = set(target_arr.tolist())
    sequence: list[int] = target_arr.tolist()

    train_mask = (s1 == "train") & (s2 == "train")
    train_all_pairs = pairs.loc[train_mask].reset_index(drop=True)
    pair_order = rngs[_STREAM_TRAIN_PAIRS].permutation(len(train_all_pairs))
    ta = train_all_pairs["qid1"].to_numpy()[pair_order]
    tb = train_all_pairs["qid2"].to_numpy()[pair_order]
    for a, b in zip(ta.tolist(), tb.tolist()):
        for q in (a, b):
            if q not in in_seq:
                in_seq.add(q)
                sequence.append(q)
    train_ids = np.sort(qids[split_of == "train"])
    rest_train = np.array([q for q in train_ids.tolist() if q not in in_seq], dtype=np.int64)
    rest_train = rest_train[rngs[_STREAM_TRAIN_REST].permutation(rest_train.shape[0])]
    sequence.extend(rest_train.tolist())
    in_seq.update(rest_train.tolist())
    heldout = np.sort(qids[split_of != "train"])
    rest_heldout = np.array([q for q in heldout.tolist() if q not in in_seq and q not in all_queries], dtype=np.int64)
    rest_heldout = rest_heldout[rngs[_STREAM_HELDOUT].permutation(rest_heldout.shape[0])]
    sequence.extend(rest_heldout.tolist())

    if len(sequence) < sizes[-1]:
        raise SplitError(
            f"Only {len(sequence)} non-query questions available; largest subset needs {sizes[-1]}."
        )
    seq = np.asarray(sequence[: sizes[-1]], dtype=np.int64)
    subsets = {n: seq[:n].copy() for n in sizes}

    # 5. Training pairs inside the development subset.
    dev_set = set(subsets[dev_subset_size].tolist())
    in_dev = train_all_pairs["qid1"].isin(dev_set) & train_all_pairs["qid2"].isin(dev_set)
    train_pairs = train_all_pairs.loc[in_dev].sort_values(["qid1", "qid2"]).reset_index(drop=True)
    if len(train_pairs) < min_train_pairs:
        raise SplitError(f"Only {len(train_pairs)} training pairs survive (< {min_train_pairs}).")

    # --- Invariant checks ----------------------------------------------------
    checks = _run_checks(
        qids=qids, pairs=pairs, assignments=assignments, train_pairs=train_pairs,
        queries_by_split=queries_by_split, ground_truth=ground_truth, subsets=subsets,
        dev_subset_size=dev_subset_size, validation_queries=validation_queries,
        test_queries=test_queries,
    )
    failed = [k for k, v in checks.items() if not v]
    if failed:
        raise SplitError(f"Split invariant checks failed: {failed}")

    # --- Write outputs ---------------------------------------------------------
    text_of = pd.Series(questions["text"].to_numpy(), index=qids)
    corpus_df = pd.DataFrame({"qid": seq, "text": text_of.reindex(seq).to_numpy()})
    q_rows = [(q, "validation") for q in queries_by_split["validation"]] + [(q, "test") for q in queries_by_split["test"]]
    queries_df = pd.DataFrame(
        {
            "qid": np.array([q for q, _ in q_rows], dtype=np.int64),
            "text": text_of.reindex([q for q, _ in q_rows]).to_numpy(),
            "split": [s for _, s in q_rows],
        }
    )
    hashes: dict[str, str] = {}
    hashes["corpus.csv"] = write_csv(corpus_df, art / "corpus.csv")
    hashes["queries.csv"] = write_csv(queries_df, art / "queries.csv")
    write_json(art / "ground_truth.json", {str(k): v for k, v in ground_truth.items()}, indent=None)
    hashes["ground_truth.json"] = sha256_file(art / "ground_truth.json")
    for n, ids in subsets.items():
        save_npy(art / "subsets" / f"corpus_{n}.npy", ids)
        hashes[f"subsets/corpus_{n}.npy"] = sha256_file(art / "subsets" / f"corpus_{n}.npy")
    hashes["split_assignments.csv"] = write_csv(assignments, proc / "split_assignments.csv")
    hashes["train_pairs.csv"] = write_csv(train_pairs, proc / "train_pairs.csv")

    counts = assignments["split"].value_counts()
    positives_per_query = np.array([len(v) for v in ground_truth.values()])
    manifest: dict[str, Any] = {
        "source": source,
        "split_seed": int(split_seed),
        "policies": {
            "components": "positive edges only, all canonical questions incl. singletons",
            "group_assignment": "seeded shuffle of sorted groups; greedy largest-deficit fill by question count",
            "query_selection": "seeded shuffle of sorted eligible IDs; skip reserved targets and IDs adjacent to selected queries; reserve all direct positives",
            "corpus_order": "targets (sorted) -> train questions in seeded train-pair order -> remaining train (seeded) -> remaining non-query held-out (seeded)",
            "subsets": "prefixes of one ordered sequence (nested)",
            "train_pairs": f"original labeled pairs with both endpoints in train partition and in corpus_{dev_subset_size}",
            "relevance": "direct positive edges only; no transitive positives",
        },
        "ratios_target": list(ratios),
        "counts": {
            "questions": int(len(qids)),
            "pairs": int(len(pairs)),
            "positive_pairs": int(len(pos)),
            **{f"{s}_questions": int(counts.get(s, 0)) for s in SPLITS},
            "groups": int(gsizes.shape[0]),
            "validation_queries": len(queries_by_split["validation"]),
            "test_queries": len(queries_by_split["test"]),
            "targets": int(len(targets)),
            "train_partition_pairs": int(len(train_all_pairs)),
            "train_pairs": int(len(train_pairs)),
            "train_pairs_positive": int((train_pairs["is_duplicate"] == 1).sum()),
            "train_pairs_negative": int((train_pairs["is_duplicate"] == 0).sum()),
            "train_pair_questions": int(len(set(train_pairs["qid1"]) | set(train_pairs["qid2"]))),
            "negative_edges_within_positive_components": neg_in_component,
            "cross_partition_pairs_excluded": int((s1 != s2).sum()),
            "unused_nonquery_questions": int(len(sequence) - sizes[-1]),
        },
        "realized_ratios": {s: float(counts.get(s, 0)) / float(len(qids)) for s in SPLITS},
        "largest_groups": [{"group_id": int(g), "size": int(c)} for g, c in largest.items()],
        "ground_truth": {
            "positives_per_query_mean": float(positives_per_query.mean()),
            "positives_per_query_max": int(positives_per_query.max()),
            "queries_with_more_than_10_positives": int((positives_per_query > 10).sum()),
        },
        "subset_sizes": sizes,
        "dev_subset_size": int(dev_subset_size),
        "fingerprints": {
            "corpus_id_set_id": id_set_fingerprint(seq),
            "corpus_order_id": id_order_fingerprint(seq),
            "query_split_id": "sha256:" + hashes["queries.csv"],
            **{f"corpus_{n}_id_set_id": id_set_fingerprint(ids) for n, ids in subsets.items()},
            "files_sha256": hashes,
        },
        "checks": checks,
    }
    write_json(proc / "split_manifest.json", manifest)
    write_json(art / "split_manifest.json", manifest)
    log.info(
        "splits: %d targets, %d train pairs (%d pos) in %d-question dev subset",
        len(targets), len(train_pairs), manifest["counts"]["train_pairs_positive"], dev_subset_size,
    )
    return manifest


def _run_checks(
    *, qids, pairs, assignments, train_pairs, queries_by_split, ground_truth, subsets,
    dev_subset_size, validation_queries, test_queries,
) -> dict[str, bool]:
    split_of = pd.Series(assignments["split"].to_numpy(), index=assignments["qid"].to_numpy())
    group_splits = assignments.groupby("group_id")["split"].nunique()
    all_q = set(queries_by_split["validation"]) | set(queries_by_split["test"])
    sizes = sorted(subsets)
    largest = set(subsets[sizes[-1]].tolist())
    smallest = set(subsets[sizes[0]].tolist())
    dev = set(subsets[dev_subset_size].tolist())
    tp_ids = set(train_pairs["qid1"]) | set(train_pairs["qid2"])
    all_targets = set(t for v in ground_truth.values() for t in v)
    return {
        "unique_question_ids": bool(len(set(qids.tolist())) == len(qids)),
        "pairs_reference_valid_ids": bool(pairs["qid1"].isin(qids).all() and pairs["qid2"].isin(qids).all()),
        "no_contradictory_edges": bool(not pairs.duplicated(["qid1", "qid2"]).any()),
        "no_group_crosses_splits": bool((group_splits == 1).all()),
        "no_heldout_ids_in_train_pairs": bool((split_of.reindex(list(tp_ids)) == "train").all()),
        "train_endpoints_in_dev_subset": bool(tp_ids <= dev),
        "queries_outside_index": bool(not (all_q & largest)),
        "targets_in_smallest_subset": bool(all_targets <= smallest),
        "nonempty_targets": bool(all(len(v) > 0 for v in ground_truth.values())),
        "query_not_own_target": bool(all(q not in v for q, v in ground_truth.items())),
        "nested_subsets": bool(all(set(subsets[a].tolist()) <= set(subsets[b].tolist()) for a, b in zip(sizes, sizes[1:]))),
        "subset_ids_unique": bool(all(np.unique(s).shape[0] == s.shape[0] for s in subsets.values())),
        "exact_subset_sizes": bool(all(subsets[n].shape[0] == n for n in sizes)),
        "exact_query_counts": bool(
            len(queries_by_split["validation"]) == validation_queries and len(queries_by_split["test"]) == test_queries
        ),
        "queries_in_correct_split": bool(
            all(split_of[q] == "validation" for q in queries_by_split["validation"])
            and all(split_of[q] == "test" for q in queries_by_split["test"])
        ),
    }
