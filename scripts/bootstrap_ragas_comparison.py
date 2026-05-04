#!/usr/bin/env python3
"""
Bootstrap CIs for comparing CounterMem vs RAGAS correlations on the matched ExpertQA subset.

Joins:
  - reports/ragas_expertqa_200.parquet (has human_support_ratio, ragas_* scores)
  - reports/expertqa_countermem_openai_0_500.parquet (has pls/rss/nr/etc)
on (question, revised_answer_string).

Outputs a compact text summary (optionally TeX).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]
    y = y[ok]
    if x.size < 3:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def bootstrap_ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan")
    lo = float(np.quantile(values, alpha / 2))
    hi = float(np.quantile(values, 1 - alpha / 2))
    return lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ragas", type=Path, default=Path("reports/ragas_expertqa_200.parquet"))
    ap.add_argument("--countermem", type=Path, default=Path("reports/expertqa_countermem_openai_0_500.parquet"))
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-tex", type=Path, default=None)
    args = ap.parse_args()

    ragas = pd.read_parquet(args.ragas)
    countermem = pd.read_parquet(args.countermem)

    keys = ["question", "revised_answer_string"]
    df = ragas.merge(countermem, how="inner", on=keys, suffixes=("_ragas", "_countermem"))
    if df.empty:
        raise SystemExit("Join is empty; check inputs/keys.")

    human = df["human_support_ratio"].astype(float).to_numpy()
    one_minus_pls = (1 - df["pls"].astype(float)).to_numpy()
    ragas_cp = df["ragas_context_precision"].astype(float).to_numpy()
    ragas_faith = df["ragas_faithfulness"].astype(float).to_numpy()

    # Gated aggregation (only reward stability when leakage is low).
    rss = df["avg_rss"].astype(float).to_numpy()
    dr = df["nr"].astype(float).to_numpy()
    ar_gated = one_minus_pls * ((rss + dr) / 2.0)

    # Point estimates.
    r_pls = pearsonr(one_minus_pls, human)
    r_ar_gated = pearsonr(ar_gated, human)
    r_cp = pearsonr(ragas_cp, human)
    r_faith = pearsonr(ragas_faith, human)

    best_ragas = max(r_cp, r_faith)
    best_ragas_name = "RAGAS Context Precision" if r_cp >= r_faith else "RAGAS Faithfulness"

    rng = np.random.default_rng(int(args.seed))
    n = len(df)
    boots = int(args.bootstrap)
    idx = rng.integers(0, n, size=(boots, n))

    def boot_r(x: np.ndarray) -> np.ndarray:
        out = np.empty(boots, dtype=float)
        for i in range(boots):
            ii = idx[i]
            out[i] = pearsonr(x[ii], human[ii])
        return out

    b_pls = boot_r(one_minus_pls)
    b_ar = boot_r(ar_gated)
    b_cp = boot_r(ragas_cp)
    b_faith = boot_r(ragas_faith)

    # Bootstrap difference vs best RAGAS per draw (choose best per draw to be conservative).
    b_best_ragas = np.maximum(b_cp, b_faith)
    b_delta_pls = b_pls - b_best_ragas
    b_delta_ar = b_ar - b_best_ragas

    ci_pls = bootstrap_ci(b_pls)
    ci_ar = bootstrap_ci(b_ar)
    ci_cp = bootstrap_ci(b_cp)
    ci_faith = bootstrap_ci(b_faith)
    ci_d_pls = bootstrap_ci(b_delta_pls)
    ci_d_ar = bootstrap_ci(b_delta_ar)

    print(f"Matched ExpertQA subset: n={n}")
    print(f"Pearson r (1-PLS vs human): {r_pls:.3f}  CI[{ci_pls[0]:.3f}, {ci_pls[1]:.3f}]")
    print(f"Pearson r (AR_gated vs human): {r_ar_gated:.3f}  CI[{ci_ar[0]:.3f}, {ci_ar[1]:.3f}]")
    print(f"Pearson r (RAGAS Context Precision vs human): {r_cp:.3f}  CI[{ci_cp[0]:.3f}, {ci_cp[1]:.3f}]")
    print(f"Pearson r (RAGAS Faithfulness vs human): {r_faith:.3f}  CI[{ci_faith[0]:.3f}, {ci_faith[1]:.3f}]")
    print(f"Best RAGAS point estimate: {best_ragas_name} (r={best_ragas:.3f})")
    print(f"Delta (1-PLS - best RAGAS): {r_pls - best_ragas:.3f}  CI[{ci_d_pls[0]:.3f}, {ci_d_pls[1]:.3f}]")
    print(f"Delta (AR_gated - best RAGAS): {r_ar_gated - best_ragas:.3f}  CI[{ci_d_ar[0]:.3f}, {ci_d_ar[1]:.3f}]")

    if args.out_tex:
        tex = (
            "\\\\begin{table}[t]\\n"
            "\\\\caption{Bootstrap 95\\\\% CIs for Pearson correlation on the matched ExpertQA subset (n=200).}"
            "\\\\label{tab:ragas-ci}\\n"
            "\\\\small\\\\centering\\n"
            "\\\\begin{tabular}{l c}\\n"
            "\\\\toprule\\n"
            "Signal & Pearson $r$ (95\\\\% CI) \\\\\\\\ \\n"
            "\\\\midrule\\n"
            f"$1-\\\\text{{PLS}}$ & ${r_pls:.3f}$ [{ci_pls[0]:.3f}, {ci_pls[1]:.3f}] \\\\\\\\ \\n"
            f"AR$_{{gated}}$ & ${r_ar_gated:.3f}$ [{ci_ar[0]:.3f}, {ci_ar[1]:.3f}] \\\\\\\\ \\n"
            f"RAGAS Context Precision & ${r_cp:.3f}$ [{ci_cp[0]:.3f}, {ci_cp[1]:.3f}] \\\\\\\\ \\n"
            f"RAGAS Faithfulness & ${r_faith:.3f}$ [{ci_faith[0]:.3f}, {ci_faith[1]:.3f}] \\\\\\\\ \\n"
            "\\\\bottomrule\\n"
            "\\\\end{tabular}\\n"
            "\\\\end{table}\\n"
        )
        args.out_tex.parent.mkdir(parents=True, exist_ok=True)
        args.out_tex.write_text(tex, encoding="utf-8")
        print(f"Wrote {args.out_tex}")


if __name__ == "__main__":
    main()

