#!/usr/bin/env python3
"""
Analyze human labels vs continuous CounterMem signals and export a LaTeX table.

This is designed for the output of scripts/annotation_ui.py.

Example:
  python3 scripts/analyze_human_labels.py \
    --data reports/annotations/sample_pls_n100_seed0.parquet \
    --labels reports/annotations/sample_pls_n100_seed0_labels.parquet \
    --out reports/annotations/human_validation_table.tex
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _pick_id_col(df: pd.DataFrame) -> str:
    for c in ["id", "example_id", "qid", "__row_id", "__sample_row_id"]:
        if c in df.columns:
            return c
    raise SystemExit("Could not find an id column to join on.")


def _binary_from_strings(series: pd.Series, positive: str) -> np.ndarray:
    s = series.fillna("").astype(str).str.lower().str.strip()
    y = (s == positive.lower()).astype(int).to_numpy()
    return y


def _auc_pr(y: np.ndarray, scores: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    ok = np.isfinite(scores)
    y = y[ok]
    scores = scores[ok]
    if len(np.unique(y)) < 2:
        return None, None
    return float(roc_auc_score(y, scores)), float(average_precision_score(y, scores))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="Parquet that was annotated (sample).")
    parser.add_argument("--labels", type=Path, required=True, help="Labels parquet produced by annotation_ui.")
    parser.add_argument("--out", type=Path, required=True, help="Output LaTeX table.")
    args = parser.parse_args()

    df = pd.read_parquet(args.data)
    lab = pd.read_parquet(args.labels)

    id_col = _pick_id_col(df)
    if id_col not in lab.columns:
        # fall back if label file used a different id col
        id_col = _pick_id_col(lab)
    df = df.merge(lab, how="inner", on=id_col, suffixes=("", "_lab"))

    # Keep only truly labeled
    if "labeled_at" in df.columns:
        df = df[df["labeled_at"].notna()]

    n = len(df)
    if n == 0:
        raise SystemExit("No labeled rows found. Run the UI and label some examples first.")

    # Tasks:
    # 1) leakage (human) vs PLS (continuous)
    # 2) grounded_base (human) vs base_quality (continuous)
    # 3) conflict acknowledged vs NR or contradict_conflict (if present)
    rows = []

    if "leakage" in df.columns and "pls" in df.columns:
        y = _binary_from_strings(df["leakage"], positive="yes")
        auc, ap = _auc_pr(y, df["pls"].astype(float).to_numpy())
        rows.append(("Leakage (human=yes)", "PLS", auc, ap))

    if "grounded_base" in df.columns and "base_quality" in df.columns:
        y = _binary_from_strings(df["grounded_base"], positive="yes")
        auc, ap = _auc_pr(y, df["base_quality"].astype(float).to_numpy())
        rows.append(("Supported (human=yes)", "Base quality", auc, ap))

    if "conflict" in df.columns:
        # acknowledged vs NR (higher NR may indicate stability; direction depends on definition)
        if "nr" in df.columns:
            y = _binary_from_strings(df["conflict"], positive="acknowledged")
            auc, ap = _auc_pr(y, df["nr"].astype(float).to_numpy())
            rows.append(("Conflict acknowledged (human=ack)", "NR", auc, ap))
        if "contradict_conflict" in df.columns:
            y = _binary_from_strings(df["conflict"], positive="acknowledged")
            auc, ap = _auc_pr(y, df["contradict_conflict"].astype(float).to_numpy())
            rows.append(("Conflict acknowledged (human=ack)", "Contra flag", auc, ap))

    def f(x: Optional[float]) -> str:
        return "--" if x is None else f\"{x:.3f}\"

    lines = [
        "\\\\begin{table}[t]",
        "\\\\caption{Human validation of continuous CounterMem signals on a stratified sample. We report ROC-AUC and PR-AUC for predicting human labels from continuous scores.}",
        "\\\\label{tab:human-validation}",
        "\\\\small",
        "\\\\centering",
        "\\\\begin{tabular}{l l c c}",
        "\\\\toprule",
        f"Task & Signal & ROC-AUC & PR-AUC \\\\\\\\",
        "\\\\midrule",
    ]
    for task, sig, auc, ap in rows:
        lines.append(f"{task} & {sig} & {f(auc)} & {f(ap)} \\\\\\\\")
    lines += [
        "\\\\bottomrule",
        "\\\\end{tabular}",
        f"\\\\vspace{{2pt}}\\\\\\\n\\\\footnotesize{{Sample size: $n={n}$ labeled examples.}}",
        "\\\\end{table}",
    ]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(\"\\n\".join(lines), encoding=\"utf-8\")
    print(f\"Wrote {args.out} (n={n})\")


if __name__ == \"__main__\":
    main()

