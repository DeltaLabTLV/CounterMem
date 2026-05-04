#!/usr/bin/env python3
"""
Build a human-annotation sample from one or more parquet artifacts.

Typical use: stratify by PLS (high/low) to validate continuous leakage signal.

Example (recommended: one combined sample across 3 RAGBench configs):
  python3 scripts/build_annotation_sample.py \
    --out reports/annotations/sample_pls_n100_seed0.parquet \
    --n 100 \
    --seed 0 \
    --strategy pls_high_low \
    --inputs \
      reports/sigir_experiments/ragbench_interventional_hotpotqa_validation_n500.parquet \
      reports/sigir_experiments/ragbench_interventional_techqa_validation_n500.parquet \
      reports/sigir_experiments/ragbench_interventional_pubmedqa_validation_n500.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd


def load_inputs(paths: List[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        df = pd.read_parquet(p)
        df = df.copy()
        df["source_file"] = str(p)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    # stable row id across concatenated sample
    out["__sample_row_id"] = np.arange(len(out), dtype=int)
    return out


def _nonempty(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.strip() != ""


def filter_valid_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows that are un-annotatable due to missing core fields.
    For RAGBench interventional artifacts, we require at least base_answer and null_answer.
    """
    out = df.copy()
    if "error" in out.columns:
        # Some artifacts record errors; keep only clean rows when possible.
        out = out[out["error"].fillna("").astype(str).str.strip() == ""]
    if "base_answer" in out.columns:
        out = out[_nonempty(out["base_answer"])]
    if "null_answer" in out.columns:
        out = out[_nonempty(out["null_answer"])]
    return out.reset_index(drop=True)


def stratified_pls_high_low(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    if "pls" not in df.columns:
        raise SystemExit("PLS stratification requested but column 'pls' not found.")
    x = df["pls"].astype(float).to_numpy()
    ok = np.isfinite(x)
    df2 = df.loc[ok].copy()
    x2 = df2["pls"].astype(float).to_numpy()

    rng = np.random.default_rng(seed)
    half = n // 2

    order = np.argsort(x2)
    low_idx = order[: max(half, 1)]
    high_idx = order[-max(half, 1) :]

    low = df2.iloc[low_idx]
    high = df2.iloc[high_idx]

    # If n is odd, add one random from middle.
    mid = df2.drop(low.index).drop(high.index)
    extra = []
    if n % 2 == 1 and len(mid) > 0:
        extra = [mid.sample(n=1, random_state=seed)]

    sample = pd.concat([low, high] + extra, ignore_index=True)
    # Shuffle final order for annotation
    sample = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return sample.head(n)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--strategy",
        type=str,
        default="pls_high_low",
        choices=["pls_high_low", "random"],
    )
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    args = parser.parse_args()

    df = load_inputs(list(args.inputs))
    if df.empty:
        raise SystemExit("No rows loaded.")
    df = filter_valid_rows(df)
    if df.empty:
        raise SystemExit("No valid rows left after filtering (empty answers/errors).")

    if args.strategy == "random":
        sample = df.sample(n=min(args.n, len(df)), random_state=args.seed).reset_index(drop=True)
    else:
        sample = stratified_pls_high_low(df, n=min(args.n, len(df)), seed=args.seed)

    # Minimal schema: keep everything; annotation UI will display relevant fields.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(args.out, index=False)
    print(f"Wrote {args.out} ({len(sample)} rows) from {len(df)} total rows")


if __name__ == "__main__":
    main()

