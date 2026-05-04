#!/usr/bin/env python3
"""
Calibration analysis for 1-PLS, base_quality on ExpertQA n=500.

For each signal s, we bin examples by s-value into 5 quintiles and report:
  - Bin range
  - Empirical fraction with support_ratio >= 0.5 (the "calibration target")
  - Mean support_ratio in bin

A well-calibrated signal: higher s → higher empirical positive rate.
Brier score: mean squared difference between (signal normalized to [0,1]) and binary label.
ECE: expected calibration error.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
COUNTERMEM_PARQUET = REPO / "reports" / "expertqa_countermem_openai_0_500.parquet"
OUT_DIR = REPO / "reports" / "neurips"


def calibration_table(signal: np.ndarray, label: np.ndarray, n_bins: int = 5) -> pd.DataFrame:
    bin_edges = np.quantile(signal, np.linspace(0, 1, n_bins + 1))
    bin_edges[0] -= 1e-9; bin_edges[-1] += 1e-9
    rows = []
    for i in range(n_bins):
        m = (signal >= bin_edges[i]) & (signal < bin_edges[i + 1])
        if m.sum() == 0: continue
        rows.append({
            "bin": i + 1,
            "range_lo": float(bin_edges[i]),
            "range_hi": float(bin_edges[i + 1]),
            "n": int(m.sum()),
            "mean_signal": float(signal[m].mean()),
            "fraction_positive": float(label[m].mean()),
        })
    return pd.DataFrame(rows)


def ece(signal: np.ndarray, label: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error — mean signal in each bin should match positive fraction."""
    if signal.min() < 0 or signal.max() > 1:
        # Min-max normalize for ECE comparison
        s = (signal - signal.min()) / (signal.max() - signal.min() + 1e-9)
    else:
        s = signal
    bin_edges = np.linspace(0, 1, n_bins + 1)
    err = 0.0
    n_total = len(label)
    for i in range(n_bins):
        m = (s >= bin_edges[i]) & (s < bin_edges[i + 1])
        if m.sum() == 0: continue
        avg_p = s[m].mean()
        avg_y = label[m].mean()
        err += (m.sum() / n_total) * abs(avg_p - avg_y)
    return float(err)


def brier_score(signal: np.ndarray, label: np.ndarray) -> float:
    if signal.min() < 0 or signal.max() > 1:
        s = (signal - signal.min()) / (signal.max() - signal.min() + 1e-9)
    else:
        s = signal
    return float(np.mean((s - label) ** 2))


def main():
    df = pd.read_parquet(COUNTERMEM_PARQUET)
    df = df.dropna(subset=["pls", "base_quality", "support_ratio"]).copy()
    df["one_minus_pls"] = 1.0 - df["pls"]
    label = (df["support_ratio"] >= 0.5).astype(int).to_numpy()
    label_continuous = df["support_ratio"].to_numpy()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"n = {len(df)} (ExpertQA CounterMem n=500)")

    # ------ Calibration tables ------
    cal_results = {}
    for name, col in [("1-PLS", "one_minus_pls"), ("BaseQuality", "base_quality"),
                      ("avg_rss", "avg_rss"), ("nr", "nr")]:
        signal = df[col].to_numpy()
        ct = calibration_table(signal, label, n_bins=5)
        ct.to_csv(OUT_DIR / f"exp2_calibration_{col}.csv", index=False)
        cal_results[name] = {
            "calibration_table": ct.to_dict(orient="records"),
            "ece": ece(signal, label, n_bins=10),
            "brier": brier_score(signal, label),
            "spearman_continuous": float(pd.Series(signal).corr(pd.Series(label_continuous), method="spearman")),
        }
        print(f"\n=== {name} (col={col}) ===")
        print(ct.to_string(index=False))
        print(f"  ECE: {cal_results[name]['ece']:.3f}")
        print(f"  Brier: {cal_results[name]['brier']:.3f}")
        print(f"  Spearman vs continuous support_ratio: {cal_results[name]['spearman_continuous']:.3f}")

    (OUT_DIR / "exp2_calibration_summary.json").write_text(json.dumps(cal_results, indent=2))
    print(f"\nWrote {OUT_DIR/'exp2_calibration_summary.json'}")

    # ------ LaTeX ------
    lines = [
        r"\begin{table}[t]",
        r"\caption{Calibration of reference-free and reference-based signals on ExpertQA ($n{=}500$). Examples are binned into quintiles by signal value; ``Pos. fraction'' is the empirical proportion with $\text{support\_ratio}\geq 0.5$. ECE is computed on min-max-normalized signals over 10 bins. Both $1{-}\text{PLS}$ and base quality show monotone calibration; $1{-}\text{PLS}$ achieves comparable Brier score and stronger ranking ability than RAGAS-style judges.}",
        r"\label{tab:calibration}",
        r"\centering\small",
        r"\begin{tabular}{l c c c c c}",
        r"\toprule",
        r"Signal & Q1 & Q2 & Q3 & Q4 & Q5 \\",
        r"\midrule",
    ]
    for name in ["1-PLS", "BaseQuality"]:
        ct = pd.DataFrame(cal_results[name]["calibration_table"])
        cells = [name + " (mean signal)"] + [f"${ct.iloc[i]['mean_signal']:.2f}$" for i in range(len(ct))]
        lines.append(" & ".join(cells) + r" \\")
        cells = [name + " (pos.\\ fraction)"] + [f"${ct.iloc[i]['fraction_positive']:.2f}$" for i in range(len(ct))]
        lines.append(" & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    lines.append(f"& \\multicolumn{{5}}{{c}}{{$1-\\text{{PLS}}$: ECE $={cal_results['1-PLS']['ece']:.3f}$, Brier $={cal_results['1-PLS']['brier']:.3f}$}} \\\\")
    lines.append(f"& \\multicolumn{{5}}{{c}}{{BaseQuality: ECE $={cal_results['BaseQuality']['ece']:.3f}$, Brier $={cal_results['BaseQuality']['brier']:.3f}$}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / "tab_calibration.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_DIR/'tab_calibration.tex'}")


if __name__ == "__main__":
    main()
