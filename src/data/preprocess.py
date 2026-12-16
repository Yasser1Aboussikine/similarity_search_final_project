"""Parse, clean and canonicalize QQP into canonical questions and labeled edges.

Outputs (in `processed_dir`):
    questions.csv          qid,text   all canonical questions, sorted by qid
    pairs.csv              qid1,qid2,is_duplicate   unordered canonical edges (qid1 < qid2)
    qid_mapping.csv        original_qid,canonical_qid
    cleaning_report.json   counts, conflicts, source fingerprint

Policies:
    * Text cleaning: Unicode NFC, trim, collapse internal whitespace. Punctuation,
      numbers and negation are preserved; no stemming or stopword removal.
    * Canonical text key: lowercase of the cleaned text (matches the tokenizer's
      lowercase policy).
    * One original ID should map to one canonical key. If an ID appears with
      different keys, `id_conflict_policy=error` fails with an audit.
      `text_identity` (the team default for the Kaggle file, which reuses 13,698
      IDs for unrelated texts) resolves it deterministically: every pair side is
      identified by its own canonical text; an ID's *primary* text is the one in
      its first occurrence (lowest pair `id`, question1 before question2); each
      text keeps the smallest original ID whose primary text it is, or receives a
      fresh ID above the original range (assigned in first-occurrence order).
      Non-primary occurrences are audited in `qid_conflicts.csv`.
    * Exact-duplicate texts across IDs collapse onto the smallest original ID.
    * Edges are unordered `(min, max)`; self-pairs are dropped (negatives audited),
      repeated identical labels are deduplicated, conflicting labels on the same
      canonical edge are dropped and audited (never silently resolved).
"""

from __future__ import annotations

import logging
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils import sha256_file, write_csv, write_json

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("id", "qid1", "qid2", "question1", "question2", "is_duplicate")


def clean_text(text: str) -> str:
    """NFC-normalize, trim and collapse whitespace. Empty result means invalid."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def canonical_key(cleaned: str) -> str:
    return cleaned.lower()


class CleaningError(ValueError):
    """Raised when the data violates a policy that must not be resolved silently."""


def _read_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False, na_filter=False, encoding="utf-8")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise CleaningError(
            f"{path} does not have the labeled QQP schema; missing columns {missing}. "
            "Expected the Kaggle 'questions.csv' with qid1/qid2/is_duplicate."
        )
    return df[list(REQUIRED_COLUMNS)]


def clean_qqp(raw_path: str | Path, out_dir: str | Path, id_conflict_policy: str = "error") -> dict[str, Any]:
    """Run the full cleaning/canonicalization stage and write the outputs."""
    if id_conflict_policy not in ("error", "text_identity"):
        raise ValueError(
            f"id_conflict_policy must be 'error' or 'text_identity', got {id_conflict_policy!r}."
        )
    raw_path = Path(raw_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "source_path": raw_path.as_posix(),
        "source_sha256": sha256_file(raw_path),
        "policies": {
            "text": "NFC + trim + collapse whitespace; canonical key = lowercase",
            "id_conflict_policy": id_conflict_policy,
            "duplicate_text": "collapse to smallest original qid (primary bindings only)",
            "edges": "unordered (min,max); drop self-pairs; dedupe identical; drop conflicting labels",
        },
    }

    df = _read_raw(raw_path)
    report["raw_rows"] = int(len(df))

    # --- Row validation -----------------------------------------------------
    pid = pd.to_numeric(df["id"], errors="coerce")
    q1 = pd.to_numeric(df["qid1"], errors="coerce")
    q2 = pd.to_numeric(df["qid2"], errors="coerce")
    label_str = df["is_duplicate"].str.strip()
    t1 = df["question1"].map(clean_text)
    t2 = df["question2"].map(clean_text)

    bad_id = pid.isna() | q1.isna() | q2.isna()
    bad_id |= (~bad_id) & ((q1 < 0) | (q2 < 0) | (q1 != q1.round()) | (q2 != q2.round()))
    bad_label = ~label_str.isin(["0", "1"])
    bad_text = (t1 == "") | (t2 == "")
    invalid = bad_id | bad_label | bad_text
    report["invalid_rows"] = {
        "total": int(invalid.sum()),
        "missing_or_bad_ids": int(bad_id.sum()),
        "missing_or_bad_label": int(bad_label.sum()),
        "empty_text": int(bad_text.sum()),
        "examples": df.loc[invalid, "id"].head(20).tolist(),
    }

    keep = ~invalid
    rows = pd.DataFrame(
        {
            "pair_id": pid[keep].astype(np.int64).to_numpy(),
            "qid1": q1[keep].astype(np.int64).to_numpy(),
            "qid2": q2[keep].astype(np.int64).to_numpy(),
            "text1": t1[keep].to_numpy(),
            "text2": t2[keep].to_numpy(),
            "label": label_str[keep].astype(np.int64).to_numpy(),
        }
    ).sort_values("pair_id", kind="mergesort").reset_index(drop=True)
    report["valid_rows"] = int(len(rows))

    # --- Question extraction & per-ID consistency --------------------------
    long = pd.concat(
        [
            pd.DataFrame({"qid": rows["qid1"], "text": rows["text1"], "pair_id": rows["pair_id"], "side": 0}),
            pd.DataFrame({"qid": rows["qid2"], "text": rows["text2"], "pair_id": rows["pair_id"], "side": 1}),
        ],
        ignore_index=True,
    )
    long["key"] = long["text"].map(canonical_key)
    long = long.sort_values(["qid", "pair_id", "side"], kind="mergesort").reset_index(drop=True)
    report["distinct_original_qids"] = int(long["qid"].nunique())

    n_keys = long.groupby("qid", sort=True)["key"].nunique()
    conflict_ids = n_keys[n_keys > 1].index.to_numpy()
    conflicts = []
    for qid in conflict_ids[:50]:
        sub = long.loc[long["qid"] == qid, ["pair_id", "text"]].drop_duplicates("text")
        conflicts.append({"qid": int(qid), "variants": sub.to_dict(orient="records")})
    report["id_text_conflicts"] = {"count": int(conflict_ids.size), "examples": conflicts}
    if conflict_ids.size and id_conflict_policy == "error":
        write_json(out / "cleaning_report.json", report)
        raise CleaningError(
            f"{conflict_ids.size} question IDs map to different texts after canonicalization "
            f"(e.g. {conflict_ids[:5].tolist()}). See {out / 'cleaning_report.json'}; rerun with "
            "data.id_conflict_policy=text_identity only if the team agrees."
        )

    # Primary binding: an ID's first occurrence (lowest pair_id, side) fixes its text.
    first = long.drop_duplicates("qid", keep="first")[["qid", "text", "key"]].reset_index(drop=True)

    # --- Canonical ID per canonical text ------------------------------------
    # Each text keeps the smallest original ID whose primary text it is. Texts that
    # only ever appear under IDs owned by other texts get fresh IDs above the range.
    owner = first.groupby("key", sort=False)["qid"].min()
    key_first_seen = long.drop_duplicates("key", keep="first").sort_values(
        ["pair_id", "side"], kind="mergesort"
    )[["key", "text"]]
    orphan_keys = key_first_seen.loc[~key_first_seen["key"].isin(owner.index)]
    next_id = int(long["qid"].max()) + 1
    fresh = pd.Series(
        np.arange(next_id, next_id + len(orphan_keys), dtype=np.int64),
        index=orphan_keys["key"].to_numpy(),
    )
    key_to_cid = pd.concat([owner.astype(np.int64), fresh])
    report["fresh_ids_assigned"] = int(len(fresh))

    first["canonical_qid"] = key_to_cid.reindex(first["key"].to_numpy()).to_numpy().astype(np.int64)
    mapping = first[["qid", "canonical_qid"]].rename(columns={"qid": "original_qid"})
    mapping = mapping.sort_values("original_qid").reset_index(drop=True)
    report["exact_text_merged_ids"] = int((mapping["original_qid"] != mapping["canonical_qid"]).sum())

    # Display text of a canonical question: first occurrence of its key.
    questions = pd.DataFrame(
        {
            "qid": key_to_cid.reindex(key_first_seen["key"].to_numpy()).to_numpy().astype(np.int64),
            "text": key_first_seen["text"].to_numpy(),
        }
    ).sort_values("qid").reset_index(drop=True)
    if questions["qid"].duplicated().any():
        raise CleaningError("Internal error: two canonical texts received the same canonical ID.")
    report["canonical_questions"] = int(len(questions))

    # Audit occurrences whose text differs from their ID's primary text.
    primary_key = pd.Series(first["key"].to_numpy(), index=first["qid"].to_numpy())
    long["primary_key"] = primary_key.reindex(long["qid"].to_numpy()).to_numpy()
    long["canonical_qid"] = key_to_cid.reindex(long["key"].to_numpy()).to_numpy().astype(np.int64)
    rebound = long.loc[long["key"] != long["primary_key"], ["qid", "pair_id", "side", "canonical_qid"]]
    rebound = rebound.rename(columns={"qid": "original_qid"}).sort_values(["pair_id", "side"])
    report["rebound_occurrences"] = int(len(rebound))

    # --- Edge canonicalization (each side resolved by its own text) ---------
    side_cid = long.set_index(["pair_id", "side"])["canonical_qid"]
    c1 = side_cid.reindex(pd.MultiIndex.from_arrays([rows["pair_id"], np.zeros(len(rows), dtype=int)])).to_numpy()
    c2 = side_cid.reindex(pd.MultiIndex.from_arrays([rows["pair_id"], np.ones(len(rows), dtype=int)])).to_numpy()
    if np.isnan(c1.astype(np.float64)).any() or np.isnan(c2.astype(np.float64)).any():
        raise CleaningError("Internal error: a pair side has no canonical ID.")
    edges = pd.DataFrame(
        {
            "qid1": np.minimum(c1, c2).astype(np.int64),
            "qid2": np.maximum(c1, c2).astype(np.int64),
            "is_duplicate": rows["label"].to_numpy(),
            "pair_id": rows["pair_id"].to_numpy(),
        }
    )
    self_mask = edges["qid1"] == edges["qid2"]
    report["self_pairs"] = {
        "total": int(self_mask.sum()),
        "positive": int((self_mask & (edges["is_duplicate"] == 1)).sum()),
        "negative": int((self_mask & (edges["is_duplicate"] == 0)).sum()),
        "negative_examples": edges.loc[self_mask & (edges["is_duplicate"] == 0), "pair_id"].head(20).tolist(),
    }
    edges = edges.loc[~self_mask]

    label_sets = edges.groupby(["qid1", "qid2"], sort=True)["is_duplicate"].agg(["min", "max", "size"])
    conflict_edges = label_sets[label_sets["min"] != label_sets["max"]]
    report["conflicting_label_edges"] = {
        "count": int(len(conflict_edges)),
        "rows_dropped": int(conflict_edges["size"].sum()),
        "examples": [[int(a), int(b)] for a, b in conflict_edges.index[:20]],
    }
    consistent = label_sets[label_sets["min"] == label_sets["max"]]
    report["repeated_identical_pair_rows_removed"] = int((consistent["size"] - 1).sum())

    pairs = pd.DataFrame(
        {
            "qid1": consistent.index.get_level_values(0).astype(np.int64),
            "qid2": consistent.index.get_level_values(1).astype(np.int64),
            "is_duplicate": consistent["min"].astype(np.int64).to_numpy(),
        }
    ).sort_values(["qid1", "qid2"]).reset_index(drop=True)

    known = set(questions["qid"].tolist())
    dangling = ~(pairs["qid1"].isin(known) & pairs["qid2"].isin(known))
    if dangling.any():
        raise CleaningError(f"{int(dangling.sum())} pairs reference missing canonical IDs.")

    report["pairs"] = {
        "total": int(len(pairs)),
        "positive": int((pairs["is_duplicate"] == 1).sum()),
        "negative": int((pairs["is_duplicate"] == 0).sum()),
    }
    report["feasibility"] = {
        "canonical_questions": int(len(questions)),
        "note": "Split stage checks whether 500k corpus + 2,000 queries are feasible.",
    }

    report["outputs"] = {
        "questions.csv": write_csv(questions, out / "questions.csv"),
        "pairs.csv": write_csv(pairs, out / "pairs.csv"),
        "qid_mapping.csv": write_csv(mapping, out / "qid_mapping.csv"),
        "qid_conflicts.csv": write_csv(rebound, out / "qid_conflicts.csv"),
    }
    write_json(out / "cleaning_report.json", report)
    log.info(
        "cleaned QQP: %d valid rows -> %d canonical questions, %d pairs (%d positive)",
        report["valid_rows"], report["canonical_questions"], report["pairs"]["total"],
        report["pairs"]["positive"],
    )
    return report
