#!/usr/bin/env python3
"""Rebuild the 10,000-pair MedHallu pool from the pinned Hugging Face revision.

Pair ordering is the one used by every MedHallu script in this directory: one row per upstream record,
id ``mh_<config>_<row>``, rows sorted by that id as a string, ``pair_id`` = position after sorting.
The script compares the pool with the recorded checksum of the pool used for the paper and writes it to
``chpc_panel/medhallu_pairs_with_questions.csv``, where ``medhallu_perm2000.py`` reads it.
"""
from __future__ import annotations
import hashlib
import os
import pandas as pd

HF_REPO = "UTAustin-AIHealth/MedHallu"
REVISION = "515060458a945c633debc6fd5baac7764416b724"   # pinned upstream revision (card: 5150604)
CONFIGS = ("pqa_labeled", "pqa_artificial")
_HERE = os.path.dirname(os.path.abspath(__file__))
POOL_CSV = os.path.join(_HERE, "chpc_panel", "medhallu_pairs_with_questions.csv")
COLUMNS = ["pair_id", "medhallu_id", "cfg", "tier", "cat", "question", "text_true", "text_false"]
POOL_SHA256 = "d06888a4e3c64d119b1de8c95dd28f92c148d11468e0d20b82de53f953f2f618"   # of these columns in the pool used for the paper


def rebuild_pool(revision: str = REVISION) -> pd.DataFrame:
    """Columns: pair_id, group, cfg, row, question, text_true, text_false, tier, cat, knowledge."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from datasets import load_dataset
    rows = []
    for cfg in CONFIGS:
        d = load_dataset(HF_REPO, cfg, split="train", revision=revision).to_pandas()
        for i, r in d.iterrows():
            rows.append({"group": f"mh_{cfg}_{i}", "cfg": cfg, "row": int(i), "question": r["Question"],
                         "text_true": r["Ground Truth"], "text_false": r["Hallucinated Answer"],
                         "tier": r["Difficulty Level"], "cat": r["Category of Hallucination"],
                         "knowledge": r["Knowledge"]})
    up = pd.DataFrame(rows).sort_values("group", kind="stable").reset_index(drop=True)
    up.insert(0, "pair_id", range(len(up)))
    assert len(up) == 10_000, len(up)
    return up


def save_pool(up: pd.DataFrame) -> None:
    """Stop unless the rebuilt pool equals the pool used for the paper (ids, texts, metadata); then write it to POOL_CSV."""
    pool = up.rename(columns={"group": "medhallu_id"})[COLUMNS]
    found = hashlib.sha256("\x1f".join(pool.astype(str).to_numpy().ravel()).encode("utf-8")).hexdigest()
    if found != POOL_SHA256:
        raise SystemExit(f"the rebuilt pool differs from the pool used for the paper (checksum {found})")
    os.makedirs(os.path.dirname(POOL_CSV), exist_ok=True)
    pool.to_csv(POOL_CSV, index=False)


if __name__ == "__main__":
    up = rebuild_pool()
    save_pool(up)
    print("pool rebuilt from", HF_REPO, "@", REVISION[:7], "- equal to the pool used for the paper, written to", os.path.relpath(POOL_CSV))
