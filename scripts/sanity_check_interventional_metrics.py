#!/usr/bin/env python3
"""
Sanity-check interventional metric columns for suspicious coincidences.

This is intended to catch issues like:
  - two columns accidentally copied/aliased (identical per-row)
  - two columns having identical mean±std by coincidence (flagged for inspection)

Example:
  python3 scripts/sanity_check_interventional_metrics.py \
    --data reports/ragbench_interventional_pubmedqa_val.parquet \
    --cols delete_abstain contradict_conflict
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


def _to_float_array(values: Iterable[object]) -> np.ndarray:
    arr = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def mean_std(arr: np.ndarray) -> tuple[float, float]:
    if arr.size == 0:
        return 0.0, 0.0
    return float(arr.mean()), float(arr.std())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--cols",
        nargs="*",
        default=None,
        help="Optional subset of columns to compare; default compares all numeric-ish columns.",
    )
    parser.add_argument(
        "--rtol",
        type=float,
        default=0.0,
        help="Relative tolerance for equality checks (default: exact).",
    )
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    if df.empty:
        raise SystemExit("Empty dataframe.")

    cols = list(args.cols) if args.cols else list(df.columns)
    cols = [c for c in cols if c in df.columns]
    if not cols:
        raise SystemExit("No matching columns to check.")

    # Identify numeric columns (including int-bools) among the selected set.
    numeric_cols: list[str] = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        if np.isfinite(s.to_numpy(dtype=float)).sum() > 0:
            numeric_cols.append(c)

    if len(numeric_cols) < 2:
        raise SystemExit("Need at least 2 numeric columns to compare.")

    print(f"Loaded {args.data} (rows={len(df)}, numeric_cols={len(numeric_cols)})")

    for a, b in itertools.combinations(numeric_cols, 2):
        sa = pd.to_numeric(df[a], errors="coerce").to_numpy(dtype=float)
        sb = pd.to_numeric(df[b], errors="coerce").to_numpy(dtype=float)

        mask = np.isfinite(sa) & np.isfinite(sb)
        if mask.sum() == 0:
            continue

        xa, xb = sa[mask], sb[mask]

        # Per-row equality check (strongest "copypasta" signal).
        if np.allclose(xa, xb, rtol=args.rtol, atol=0.0):
            print(f"[IDENTICAL] {a} == {b} on {mask.sum()} rows")
            continue

        # Coincidental distribution equality (mean/std match).
        ma, sda = mean_std(xa)
        mb, sdb = mean_std(xb)
        if (ma == mb) and (sda == sdb):
            # For Bernoulli variables, mean==mb implies std matches too;
            # flag anyway since it looks like a bug in a table.
            print(f"[SAME mean±std] {a} ({ma:.6f}±{sda:.6f}) == {b} ({mb:.6f}±{sdb:.6f})")

    return None


if __name__ == "__main__":
    main()

