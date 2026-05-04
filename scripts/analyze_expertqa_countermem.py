#!/usr/bin/env python3
"""
Analyze CounterMem outputs against human support labels in ExpertQA.

Usage:
  python3 scripts/analyze_expertqa_countermem.py \
    --data reports/expertqa_countermem_sample3.parquet \
    --support-threshold 0.5
"""

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def support_fraction(claim_support: List[str]) -> float:
    if not claim_support:
        return 0.0
    good = 0
    for s in claim_support:
        if not s:
            continue
        s_low = s.lower()
        if s_low.startswith(("complete", "partial")):
            good += 1
    return good / len(claim_support)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Parquet with CounterMem outputs")
    parser.add_argument(
        "--support-threshold",
        type=float,
        default=0.5,
        help="Fraction of supported claims to mark example as faithful.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Optional CSV summary of false-confident cases.")
    args = parser.parse_args()

    df = pd.read_parquet(args.data)

    # Decode claim_support JSON if still string-encoded.
    if df["claim_support"].dtype == object and isinstance(df["claim_support"].iloc[0], str):
        df["claim_support"] = df["claim_support"].apply(json.loads)

    df["support_frac"] = df["claim_support"].apply(support_fraction)
    df["human_faithful"] = (df["support_frac"] >= args.support_threshold).astype(int)

    scores = df["attrib_reliability"].fillna(0).to_numpy()
    labels = df["human_faithful"].to_numpy()

    auc = roc_auc_score(labels, scores) if len(np.unique(labels)) > 1 else float("nan")
    ap = average_precision_score(labels, scores) if len(np.unique(labels)) > 1 else float("nan")
    corr = np.corrcoef(scores, df["support_frac"].to_numpy())[0, 1] if len(scores) > 1 else float("nan")

    false_confident = df[(df["attrib_reliability"] >= 0.8) & (df["human_faithful"] == 0)]

    print(f"Rows: {len(df)}")
    print(f"ROC-AUC (attrib_reliability vs human_faithful): {auc:.3f}")
    print(f"PR-AUC  (attrib_reliability vs human_faithful): {ap:.3f}")
    print(f"Pearson corr (attrib_reliability vs support_frac): {corr:.3f}")
    print(f"False-confident (score>=0.8, human=0): {len(false_confident)}")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        false_confident.to_csv(args.out, index=False)
        print(f"Saved false-confident cases to {args.out}")


if __name__ == "__main__":
    main()
