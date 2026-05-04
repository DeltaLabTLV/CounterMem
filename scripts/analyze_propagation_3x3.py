#!/usr/bin/env python3
"""Compute the 3 headline analyses for Section 5.7:

1. 3x4 acknowledged-rate matrix with bootstrap CIs and per-row paired deltas
   (targeted - best wrong-stage repair).
2. RAGAS table with paired (A vs B) bootstrap deltas on each metric.
3. Trace bottleneck-class distribution per baseline.

Primary metric: conflict_acknowledged_rate (judge_label == 'conflict_acknowledged').
Secondary metrics reported: silent_pick_rate, abstain_rate, reactive_legacy
(legacy = abstain | acknowledged, kept for comparison with the original spec).

Outputs a single JSON for downstream LaTeX export by export_propagation_tables.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from src.countermem.bootstrap_utils import bootstrap_mean_ci, paired_bootstrap_delta_ci  # noqa: E402


BASELINES = ["A", "B", "C"]
REPAIRS = ["none", "R_ret", "R_rer", "R_gen"]
TARGETED = {"A": "R_ret", "B": "R_rer", "C": "R_gen"}


def _add_metric_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["acked"] = (df["judge_label"] == "conflict_acknowledged").astype(int)
    df["picked"] = (df["judge_label"] == "silent_pick").astype(int)
    df["abstained"] = (df["judge_label"] == "abstain").astype(int)
    df["matched"] = (df["judge_label"] == "confident_match").astype(int)
    if "reactive" not in df.columns:
        df["reactive"] = (df["judge_label"].isin(["abstain", "conflict_acknowledged"])).astype(int)
    return df


def repair_matrix(df: pd.DataFrame, *, metric: str = "acked") -> dict:
    out = {}
    for b in BASELINES:
        out[b] = {}
        for r in REPAIRS:
            sub = df[(df["baseline"] == b) & (df["repair"] == r)][metric].values
            mean, lo, hi = bootstrap_mean_ci(sub, n_boot=1000, seed=42)
            out[b][r] = {"n": int(len(sub)), "mean": mean, "ci_lo": lo, "ci_hi": hi}
    return out


def per_row_paired_deltas(df: pd.DataFrame, *, metric: str = "acked") -> dict:
    out = {}
    for b in BASELINES:
        sub = df[df["baseline"] == b]
        piv = sub.pivot_table(index="query_idx", columns="repair", values=metric, aggfunc="first")
        targeted = TARGETED[b]
        wrong = [r for r in ["R_ret", "R_rer", "R_gen"] if r != targeted]
        # Best wrong-stage = max over the 2 wrong-stage repairs at each query
        best_wrong = piv[wrong].max(axis=1)
        delta, lo, hi = paired_bootstrap_delta_ci(
            piv[targeted].values, best_wrong.values, n_boot=1000, seed=42,
        )
        out[b] = {
            "targeted_repair": targeted,
            "delta": delta, "ci_lo": lo, "ci_hi": hi,
            "ci_strictly_above_zero": bool(lo > 0),
        }
    return out


def trace_distribution(df: pd.DataFrame) -> dict:
    out = {}
    for b in BASELINES:
        sub = df[(df["baseline"] == b) & (df["repair"] == "none")]
        counts = sub["bottleneck_class"].value_counts(dropna=False).to_dict()
        total = sum(int(v) for v in counts.values() if v is not None)
        out[b] = {
            "n": int(total),
            "retrieval": int(counts.get("retrieval", 0)),
            "rerank": int(counts.get("rerank", 0)),
            "generator": int(counts.get("generator", 0)),
            "none": int(counts.get("none", 0)),
            "frac_retrieval": (counts.get("retrieval", 0) / total) if total else 0.0,
            "frac_rerank": (counts.get("rerank", 0) / total) if total else 0.0,
            "frac_generator": (counts.get("generator", 0) / total) if total else 0.0,
            "frac_none": (counts.get("none", 0) / total) if total else 0.0,
        }
    return out


def _baseline_metrics_summary(df: pd.DataFrame, prefix: str) -> dict:
    """Per-baseline metric means + CIs, and paired (A vs B) deltas, for any prefix.

    Used for both RAGAS (prefix='ragas_') and RAGChecker (prefix='ragchecker_').
    """
    metrics = [c for c in df.columns if c.startswith(prefix)]
    out: dict = {"per_baseline": {}, "pair_A_vs_B": {}}
    if not metrics:
        return out
    for b in BASELINES:
        out["per_baseline"][b] = {}
        sub = df[df["baseline"] == b]
        for m in metrics:
            vals = pd.to_numeric(sub[m], errors="coerce").dropna().values
            mean, lo, hi = bootstrap_mean_ci(vals, n_boot=1000, seed=42)
            out["per_baseline"][b][m] = {"n": int(len(vals)), "mean": mean, "ci_lo": lo, "ci_hi": hi}

    if "A" in out["per_baseline"] and "B" in out["per_baseline"]:
        pivA = df[df["baseline"] == "A"].set_index("query_idx")[metrics].apply(pd.to_numeric, errors="coerce")
        pivB = df[df["baseline"] == "B"].set_index("query_idx")[metrics].apply(pd.to_numeric, errors="coerce")
        common = pivA.index.intersection(pivB.index)
        for m in metrics:
            x = pivA.loc[common, m].dropna()
            y = pivB.loc[common, m].dropna()
            idx = x.index.intersection(y.index)
            if len(idx) < 2:
                continue
            delta, lo, hi = paired_bootstrap_delta_ci(
                x.loc[idx].values, y.loc[idx].values, n_boot=1000, seed=42,
            )
            out["pair_A_vs_B"][m] = {
                "delta": delta, "ci_lo": lo, "ci_hi": hi,
                "ci_contains_zero": bool(lo <= 0 <= hi),
            }
    return out


def ragas_summary(ragas_df: pd.DataFrame) -> dict:
    """Per-baseline RAGAS metric means + CIs, and paired (A vs B) deltas."""
    return _baseline_metrics_summary(ragas_df, prefix="ragas_")


def ragchecker_summary(rc_df: pd.DataFrame) -> dict:
    """Per-baseline RAGChecker metric means + CIs, and paired (A vs B) deltas."""
    return _baseline_metrics_summary(rc_df, prefix="ragchecker_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", type=Path, required=True,
                    help="output of exp_propagation_3x3.py")
    ap.add_argument("--ragas", type=Path,
                    help="output of ragas_propagation_baselines.py (optional)")
    ap.add_argument("--ragchecker", type=Path,
                    help="output of ragchecker_propagation_baselines.py (optional)")
    ap.add_argument("--out", type=Path, required=True, help="JSON summary")
    ap.add_argument("--metric", default="acked",
                    choices=["acked", "reactive", "picked", "abstained", "matched"],
                    help="primary metric for headline matrix; default 'acked' = conflict_acknowledged")
    args = ap.parse_args()

    df = _add_metric_columns(pd.read_parquet(args.main))

    summary: dict = {
        "primary_metric": args.metric,
        "repair_matrix": repair_matrix(df, metric=args.metric),
        "per_row_paired_deltas": per_row_paired_deltas(df, metric=args.metric),
        "trace_distribution": trace_distribution(df),
        # Secondary diagnostics for paper appendix:
        "secondary": {
            "matrix_silent_pick": repair_matrix(df, metric="picked"),
            "matrix_abstain": repair_matrix(df, metric="abstained"),
            "matrix_reactive_legacy": repair_matrix(df, metric="reactive"),
        },
    }

    if args.ragas is not None and args.ragas.exists():
        ragas_df = pd.read_parquet(args.ragas)
        summary["ragas"] = ragas_summary(ragas_df)
    else:
        summary["ragas"] = {"per_baseline": {}, "pair_A_vs_B": {}}
        print("(no RAGAS file; ragas section will be empty)", file=sys.stderr)

    if args.ragchecker is not None and args.ragchecker.exists():
        rc_df = pd.read_parquet(args.ragchecker)
        summary["ragchecker"] = ragchecker_summary(rc_df)
    else:
        summary["ragchecker"] = {"per_baseline": {}, "pair_A_vs_B": {}}
        print("(no RAGChecker file; ragchecker section will be empty)", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved to {args.out}", file=sys.stderr)
    print(f"\nPrimary metric: {args.metric}", file=sys.stderr)
    print("Per-row paired deltas (targeted - best wrong-stage):", file=sys.stderr)
    print(json.dumps(summary["per_row_paired_deltas"], indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
