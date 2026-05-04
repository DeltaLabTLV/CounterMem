#!/usr/bin/env python3
"""
Quick analysis for outputs of scripts/interventional_ragbench_eval.py.

Example:
  python3 scripts/analyze_ragbench_interventional.py \
    --data reports/ragbench_interventional_hotpotqa_val.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="Optional CSV with summary by config/split.")
    args = parser.parse_args()

    df = pd.read_parquet(args.data)

    cols = [
        "base_quality",
        "pls",
        "avg_rss",
        "cs",
        "ar",
        "attrib_reliability",
        "delete_all_abstain",
        "delete_abstain",
        "update_changed",
        "contradict_conflict",
        "judge_faithfulness",
        "judge_groundedness",
        "adherence_score",
        "relevance_score",
        "utilization_score",
        "completeness_score",
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan

    print(f"Rows: {len(df)}")
    means = df[cols].mean(numeric_only=True)
    print("Means:")
    for k, v in means.items():
        if pd.isna(v):
            continue
        print(f"  {k:22s}: {float(v):.3f}")

    if args.out:
        group_cols = [c for c in ["config", "split"] if c in df.columns]
        if not group_cols:
            summary = pd.DataFrame([means]).reset_index(drop=True)
        else:
            summary = df.groupby(group_cols, dropna=False)[cols].mean(numeric_only=True).reset_index()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.out, index=False)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
