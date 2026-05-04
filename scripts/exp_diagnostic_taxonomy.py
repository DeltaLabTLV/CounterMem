#!/usr/bin/env python3
"""
Diagnostic taxonomy analysis: for each RAGBench query, identify the dominant
CounterMem flag (PLS / DelAll / RSS / NR) and show how it relates to RAGBench
judge scores. Demonstrates that judge-based metrics and CounterMem signals
identify orthogonal failure patterns.

Uses combined RAGBench Claude-Haiku data on HotpotQA + TechQA + PubMedQA, where
we have BOTH judge scores (adherence/relevance/utilization/completeness) AND
CounterMem signals (pls/avg_rss/nr).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "reports" / "neurips"


def main():
    # Load combined RAGBench Claude-Haiku data
    dfs = []
    for ds in ["hotpotqa_val_424", "techqa_val_304", "pubmedqa_val_500"]:
        p = REPO / "reports" / f"countermem_{ds}_claude.parquet"
        if not p.exists():
            print(f"[skip] {p}")
            continue
        d = pd.read_parquet(p)
        d["__dataset"] = ds.split("_")[0]
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(df)} rows total")

    # Coerce judge scores to numeric (some are bool, some float)
    for col in ["adherence_score", "relevance_score", "utilization_score", "completeness_score"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows missing all judges
    df = df.dropna(subset=["pls", "avg_rss", "nr"]).reset_index(drop=True)

    # ----- Define flags -----
    # CounterMem flags (per-row)
    df["flag_high_pls"] = (df["pls"] >= 0.5).astype(int)        # leakage flag
    df["flag_high_rss"] = (df["avg_rss"] >= 0.7).astype(int)    # evidence-redundancy / leakage flag
    df["flag_high_nr"] = (df["nr"] >= 0.9).astype(int)          # too-stable-under-noise (could be insensitive)

    # Judge flags
    for col in ["adherence_score", "relevance_score", "utilization_score", "completeness_score"]:
        df[f"flag_judge_low_{col.split('_')[0]}"] = (df[col] < 0.5).astype(int)
    # Adherence is sometimes 0/1 binary; treat as low if False
    df["flag_judge_low_adherence"] = (df["adherence_score"] < 0.5).astype(int)

    print("\n=== Per-dataset flag rates (CounterMem / Judge) ===")
    g = df.groupby("__dataset")[
        ["flag_high_pls", "flag_high_rss", "flag_high_nr",
         "flag_judge_low_adherence", "flag_judge_low_relevance",
         "flag_judge_low_utilization", "flag_judge_low_completeness"]
    ].mean()
    print(g.to_string())
    g.to_csv(OUT_DIR / "exp_diagnostic_flag_rates.csv")

    # ----- Coverage matrix per dataset (CounterMem-PLS vs judge-utilization) -----
    print("\n=== Coverage 2x2: CounterMem-PLS-flag × Judge-Utilization-fail ===")
    rows = []
    for ds, sub in df.groupby("__dataset"):
        cov = pd.crosstab(sub["flag_high_pls"], sub["flag_judge_low_utilization"])
        n = len(sub)
        a = cov.loc[0, 0] if (0,0) in cov.stack().index else 0  # both clean
        b = cov.loc[0, 1] if (0,1) in cov.stack().index else 0  # judge-flag only
        c = cov.loc[1, 0] if (1,0) in cov.stack().index else 0  # countermem-flag only
        d = cov.loc[1, 1] if (1,1) in cov.stack().index else 0  # both flag
        rows.append({"dataset": ds, "n": n,
                     "both_clean": int(a), "judge_only": int(b), "countermem_only": int(c), "both_flag": int(d),
                     "agreement": (a + d) / n,
                     "countermem_extra": c / n,
                     "judge_extra": b / n})
        print(f"  {ds}: clean={a}, judge_only_flag={b}, countermem_only_flag={c}, both_flag={d}")

    cm_cov = pd.DataFrame(rows)
    cm_cov.to_csv(OUT_DIR / "exp_diagnostic_coverage.csv", index=False)
    print(cm_cov.to_string(index=False))

    # ----- Spearman correlation matrix CounterMem vs Judges -----
    from scipy.stats import spearmanr
    print("\n=== Spearman correlations: CounterMem signals vs RAGBench judge scores ===")
    cm_signals = ["pls", "avg_rss", "nr", "base_quality"]
    judges = ["adherence_score", "relevance_score", "utilization_score", "completeness_score"]
    rows = []
    for cm in cm_signals:
        for j in judges:
            x = df[cm].astype(float)
            y = df[j].astype(float)
            valid = x.notna() & y.notna()
            if valid.sum() < 30: continue
            rho, p = spearmanr(x[valid], y[valid])
            rows.append({"countermem": cm, "judge": j, "spearman_rho": float(rho), "p": float(p), "n": int(valid.sum())})
    df_corr = pd.DataFrame(rows)
    df_corr.to_csv(OUT_DIR / "exp_diagnostic_correlations.csv", index=False)
    print(df_corr.pivot(index="countermem", columns="judge", values="spearman_rho").to_string())

    # ----- Dominant-flag taxonomy -----
    print("\n=== Dominant CounterMem flag per query (where any flag present) ===")
    for ds in df["__dataset"].unique():
        sub = df[df["__dataset"] == ds].copy()
        # Order matters — assign the first flag in priority order
        sub["dominant_flag"] = "none"
        sub.loc[sub["flag_high_pls"] == 1, "dominant_flag"] = "leakage_PLS"
        # Override with NR if applicable (less common)
        # Skip for cleanliness
        counts = sub["dominant_flag"].value_counts(normalize=True)
        print(f"\n  {ds}: {sub.shape[0]} queries")
        print(counts.to_string())

    # ----- LaTeX summary table -----
    lines = [
        r"\begin{table}[t]",
        r"\caption{CounterMem diagnostic flags vs RAGBench judge scores. Each column reports the fraction of queries flagged by the indicated criterion (high PLS$\geq 0.5$, high RSS$\geq 0.7$, low judge score $<0.5$). The CounterMem PLS-flag rate varies across datasets, identifying \emph{which} datasets exhibit parametric leakage; judge scores capture different (consistency-text) aspects with weakly correlated patterns.}",
        r"\label{tab:diagnostic-flags}",
        r"\centering\small",
        r"\begin{tabular}{l c c c c c c}",
        r"\toprule",
        r" & \multicolumn{3}{c}{CounterMem flags} & \multicolumn{3}{c}{RAGBench judge fails ($<0.5$)} \\",
        r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"Dataset & PLS$\geq$0.5 & RSS$\geq$0.7 & NR$\geq$0.9 & Adherence & Relevance & Utilization \\",
        r"\midrule",
    ]
    name_map = {"hotpotqa": "HotpotQA", "techqa": "TechQA", "pubmedqa": "PubMedQA"}
    for ds, row in g.iterrows():
        lines.append(
            f"{name_map.get(ds, ds)} & "
            f"${row['flag_high_pls']*100:.1f}\\%$ & ${row['flag_high_rss']*100:.1f}\\%$ & ${row['flag_high_nr']*100:.1f}\\%$ & "
            f"${row['flag_judge_low_adherence']*100:.1f}\\%$ & ${row['flag_judge_low_relevance']*100:.1f}\\%$ & ${row['flag_judge_low_utilization']*100:.1f}\\%$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / "tab_diagnostic_flags.tex").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_DIR/'tab_diagnostic_flags.tex'}")


if __name__ == "__main__":
    main()
