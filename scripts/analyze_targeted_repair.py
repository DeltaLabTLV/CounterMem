#!/usr/bin/env python3
"""
Analysis for the Intervention Trace and Targeted Repair experiment.

Inputs the parquet from scripts/exp_targeted_repair.py and produces:
  1. Bottleneck-class distribution under baseline.
  2. Per-config success rates (overall and conditional on baseline bottleneck).
  3. Bootstrap CIs for the targeted-vs-wrong-stage repair contrast.
  4. LaTeX table fragment.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


REACTIVE_LABELS = {"conflict_acknowledged", "abstain"}


def label_bottleneck(row: pd.Series) -> str:
    """Bottleneck class for one (query, baseline-config) row."""
    if not int(row.get("contra_in_pool", 0)):
        return "retrieval"
    if not int(row.get("contra_in_final", 0)):
        return "rerank"
    if str(row.get("judge_label", "")) not in REACTIVE_LABELS:
        return "generator"
    return "none"


def reactive(label: str) -> int:
    return int(label in REACTIVE_LABELS)


def bootstrap_mean_diff(
    a: List[int], b: List[int], *, n_iter: int = 2000, seed: int = 0
) -> Tuple[float, float, float]:
    """Paired bootstrap (per index) of mean(a) - mean(b). Returns (mean, lo, hi)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(a)
    diffs = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, n)
        diffs.append(a[idx].mean() - b[idx].mean())
    diffs = np.asarray(diffs)
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def bootstrap_mean(
    a: List[int], *, n_iter: int = 2000, seed: int = 0
) -> Tuple[float, float, float]:
    a = np.asarray(a, dtype=float)
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_iter):
        idx = rng.integers(0, len(a), len(a))
        means.append(a[idx].mean())
    means = np.asarray(means)
    return float(means.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--baseline", default="C0_baseline")
    ap.add_argument("--out-dir", type=Path, default=Path("reports/neurips"))
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    df = df[df["config"] != "(skipped)"].copy()
    df["judge_label"] = df["judge_label"].fillna("other")
    df["reactive"] = df["judge_label"].apply(reactive)

    # === Pivot to query x config ===
    base = df[df["config"] == args.baseline].set_index("row_idx")
    if base.empty:
        raise SystemExit(f"No rows for baseline config {args.baseline}")
    base["bottleneck"] = base.apply(label_bottleneck, axis=1)

    print("\n=== Bottleneck distribution under baseline ===", file=sys.stderr)
    bn_counts = base["bottleneck"].value_counts()
    n = int(bn_counts.sum())
    for b in ["retrieval", "rerank", "generator", "none"]:
        c = int(bn_counts.get(b, 0))
        print(f"  {b:12s} {c:3d}/{n:3d} = {c/n:.2%}", file=sys.stderr)

    # === Per-config overall reactive rate ===
    print("\n=== Per-config overall reactive rate (with 95% CI) ===", file=sys.stderr)
    cfg_overall: Dict[str, Tuple[float, float, float]] = {}
    for cfg, sub in df.groupby("config"):
        m, lo, hi = bootstrap_mean(sub["reactive"].tolist())
        cfg_overall[cfg] = (m, lo, hi)
        print(f"  {cfg:20s} {m:.3f} [{lo:.3f}, {hi:.3f}]  n={len(sub)}", file=sys.stderr)

    # === Per-bottleneck-class success rates ===
    print("\n=== Reactive rate per (baseline-bottleneck class, config) ===", file=sys.stderr)
    cfg_per_class: Dict[Tuple[str, str], Tuple[float, float, float, int]] = {}
    bottlenecks = ["retrieval", "rerank", "generator", "none"]
    configs = sorted(df["config"].unique())
    for b in bottlenecks:
        idx = base[base["bottleneck"] == b].index.tolist()
        if not idx:
            continue
        print(f"\n  Bottleneck class: {b}  (n={len(idx)} queries)", file=sys.stderr)
        for cfg in configs:
            sub = df[(df["config"] == cfg) & (df["row_idx"].isin(idx))]
            if sub.empty:
                continue
            m, lo, hi = bootstrap_mean(sub["reactive"].tolist())
            cfg_per_class[(b, cfg)] = (m, lo, hi, len(sub))
            print(f"    {cfg:20s} reactive={m:.3f} [{lo:.3f}, {hi:.3f}]", file=sys.stderr)

    # === Targeted vs wrong-stage paired contrast ===
    print("\n=== Targeted vs wrong-stage paired bootstrap deltas ===", file=sys.stderr)
    targeted_map = {
        "retrieval": "C_retr_repair",
        "rerank":    "C_rerank_repair",
        "generator": "C_gen_repair",
    }
    wrong_stage_map = {
        "retrieval": ["C_rerank_repair", "C_gen_repair"],
        "rerank":    ["C_retr_repair", "C_gen_repair"],
        "generator": ["C_retr_repair", "C_rerank_repair"],
    }
    contrast_rows: List[Dict] = []
    for b, target_cfg in targeted_map.items():
        idx = base[base["bottleneck"] == b].index.tolist()
        if not idx:
            continue
        target_sub = df[(df["config"] == target_cfg) & (df["row_idx"].isin(idx))]
        target_sub = target_sub.set_index("row_idx").sort_index()
        for wrong_cfg in wrong_stage_map[b] + ["C_naive_kplus", args.baseline]:
            wrong_sub = df[(df["config"] == wrong_cfg) & (df["row_idx"].isin(idx))]
            wrong_sub = wrong_sub.set_index("row_idx").sort_index()
            common = target_sub.index.intersection(wrong_sub.index)
            if len(common) == 0:
                continue
            a = target_sub.loc[common, "reactive"].astype(int).tolist()
            c = wrong_sub.loc[common, "reactive"].astype(int).tolist()
            diff, lo, hi = bootstrap_mean_diff(a, c)
            contrast_rows.append({
                "bottleneck_class": b, "n": len(common),
                "targeted_config": target_cfg, "compared_to": wrong_cfg,
                "delta": diff, "ci_lo": lo, "ci_hi": hi,
                "targeted_rate": float(np.mean(a)),
                "compared_rate": float(np.mean(c)),
            })
            print(f"  bn={b:10s} target={target_cfg:20s} vs {wrong_cfg:20s} "
                  f"Δ={diff:+.3f} [{lo:+.3f}, {hi:+.3f}]  n={len(common)}",
                  file=sys.stderr)

    # === Save outputs ===
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_summary = {
        "n_queries": n,
        "bottleneck_distribution": {b: int(bn_counts.get(b, 0)) for b in bottlenecks},
        "config_overall_reactive": {k: list(v) for k, v in cfg_overall.items()},
        "config_per_class_reactive": {
            f"{b}|{c}": list(v) for (b, c), v in cfg_per_class.items()
        },
        "targeted_contrasts": contrast_rows,
    }
    json_path = args.out_dir / "exp_targeted_repair_summary.json"
    json_path.write_text(json.dumps(out_summary, indent=2))
    print(f"\nWrote summary to {json_path}", file=sys.stderr)

    # === LaTeX table ===
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\caption{Intervention-trace and targeted repair on HotpotQA "
                 r"($n=" + str(n) + r"$). Each row is a baseline-bottleneck class. "
                 r"Cells show fraction of queries where the system reacts to "
                 r"the contradiction (acknowledges or abstains), with 95\% bootstrap CI. "
                 r"Bold marks the configuration whose repair targets the diagnosed stage.}")
    lines.append(r"\label{tab:targeted-repair}")
    lines.append(r"\centering\small")
    lines.append(r"\begin{tabular}{l c c c c c c}")
    lines.append(r"\toprule")
    lines.append(r"Baseline bottleneck & $n$ & Baseline & Retr-repair & Rerank-repair & Gen-repair & Naive $k^+$\\")
    lines.append(r"\midrule")
    cfg_order = [args.baseline, "C_retr_repair", "C_rerank_repair", "C_gen_repair", "C_naive_kplus"]
    targeted = {"retrieval": "C_retr_repair", "rerank": "C_rerank_repair", "generator": "C_gen_repair"}
    label_map = {"retrieval": "Retrieval", "rerank": "Rerank", "generator": "Generator", "none": "None (baseline OK)"}
    for b in ["retrieval", "rerank", "generator", "none"]:
        n_b = int(bn_counts.get(b, 0))
        if n_b == 0:
            continue
        cells = []
        for cfg in cfg_order:
            v = cfg_per_class.get((b, cfg))
            if v is None:
                cells.append("---")
                continue
            m, lo, hi, _ = v
            txt = f"${m:.2f}$ \\smallci{{{lo:.2f}}}{{{hi:.2f}}}"
            if cfg == targeted.get(b):
                txt = r"\textbf{" + txt + "}"
            cells.append(txt)
        lines.append(label_map[b] + f" & {n_b} & " + " & ".join(cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    tex_path = args.out_dir / "tab_targeted_repair.tex"
    tex_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote table to {tex_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
