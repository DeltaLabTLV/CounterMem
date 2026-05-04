#!/usr/bin/env python3
"""
Recompute key answer-similarity-driven metrics on cached interventional outputs,
replacing token-overlap F1 with SAS (Sentence-BERT bi-encoder cosine).

This is meant to update paper tables without re-running any LLM calls.

It overwrites:
  - base_quality
  - pls
  - cs (and nr if present as alias)
  - update_changed (if update_new_ref is present)

While preserving the old values in *_token_f1 columns where applicable.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple
import sys

import pandas as pd

# Allow importing `src.countermem.*` when running as a script.
REPO_ROOT = Path(__file__).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from src.countermem.metrics import sas_similarity_pairs  # noqa: E402


def _pairs(df: pd.DataFrame, a_col: str, b_col: str) -> List[Tuple[str, str]]:
    a = df.get(a_col, pd.Series([""] * len(df))).fillna("").astype(str).tolist()
    b = df.get(b_col, pd.Series([""] * len(df))).fillna("").astype(str).tolist()
    return list(zip(a, b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    df = pd.read_parquet(args.inp)

    # Preserve old columns if they exist.
    for col in ["base_quality", "pls", "cs", "nr", "update_changed"]:
        if col in df.columns and f"{col}_token_f1" not in df.columns:
            df[f"{col}_token_f1"] = df[col]

    # base_quality: similarity(base_answer, response/reference)
    if "base_answer" in df.columns and "response" in df.columns:
        df["base_quality"] = sas_similarity_pairs(_pairs(df, "base_answer", "response"))

    # pls: similarity(base_answer, null_answer)
    if "base_answer" in df.columns and "null_answer" in df.columns:
        df["pls"] = sas_similarity_pairs(_pairs(df, "base_answer", "null_answer"))

    # cs: similarity(base_answer, contradict_answer) if present
    if "base_answer" in df.columns and "contradict_answer" in df.columns:
        cs_scores = sas_similarity_pairs(_pairs(df, "base_answer", "contradict_answer"))
        df["cs"] = cs_scores
        if "nr" in df.columns:
            df["nr"] = cs_scores

    # update_changed: compare similarity to update_new_ref (if present)
    if {"base_answer", "update_answer", "update_new_ref"}.issubset(set(df.columns)):
        base_ref = sas_similarity_pairs(_pairs(df, "base_answer", "update_new_ref"))
        upd_ref = sas_similarity_pairs(_pairs(df, "update_answer", "update_new_ref"))
        df["update_changed"] = [1 if u > b else 0 for b, u in zip(base_ref, upd_ref)]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Wrote {args.out} (rows={len(df)})")


if __name__ == "__main__":
    main()

