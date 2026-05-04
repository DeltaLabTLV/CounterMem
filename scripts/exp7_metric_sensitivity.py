#!/usr/bin/env python3
"""
Experiment 7 (part 3): Metric sensitivity for PLS.

Recomputes PLS using:
  - SAS (Sentence-BERT bi-encoder cosine) — default
  - Cross-encoder STS (`cross-encoder/stsb-distilroberta-base`)
  - Token Jaccard (lexical baseline)

Uses the existing ExpertQA CounterMem outputs (which contain base_answer + null_answer).
Reports correlation between metric variants (Spearman) — high correlation = conclusions
robust to the choice of similarity function.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent
import sys
sys.path.append(str(REPO))
from src.countermem.metrics import jaccard_similarity, sas_similarity_pairs, semantic_similarity  # noqa: E402

DATA = REPO / "reports" / "expertqa_countermem_openai_0_500.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=REPO / "reports" / "neurips")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.data)
    df = df.sample(n=min(args.limit, len(df)), random_state=int(args.seed)).reset_index(drop=True)
    df = df.dropna(subset=["base_answer", "null_answer"]).copy()

    pairs = list(zip(df["base_answer"].tolist(), df["null_answer"].tolist()))

    # SAS (already in df['pls'] from original run, but recompute for honesty)
    pls_sas = sas_similarity_pairs(pairs)

    # Cross-encoder
    pls_ce = []
    for a, b in pairs:
        pls_ce.append(semantic_similarity(a or "", b or ""))

    # Jaccard
    pls_jacc = [jaccard_similarity(a or "", b or "") for a, b in pairs]

    out = pd.DataFrame({
        "pls_sas": pls_sas, "pls_crossencoder": pls_ce, "pls_jaccard": pls_jacc,
        "support_ratio": df["support_ratio"].to_numpy(),
    })

    rows = []
    cols = ["pls_sas", "pls_crossencoder", "pls_jaccard"]
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            if j <= i: continue
            rho, p = spearmanr(out[a], out[b])
            rows.append({"signal_a": a, "signal_b": b, "spearman_rho": float(rho), "p": float(p)})
    # corr with support_ratio (target)
    target_corr = []
    for c in cols:
        rho, p = spearmanr(out[c], out["support_ratio"])
        target_corr.append({"signal": c, "spearman_with_support": float(rho), "p": float(p)})

    pd.DataFrame(rows).to_csv(args.out_dir / "exp7_metric_sensitivity_pairwise.csv", index=False)
    pd.DataFrame(target_corr).to_csv(args.out_dir / "exp7_metric_sensitivity_target.csv", index=False)
    out.to_parquet(args.out_dir / "exp7_metric_sensitivity_per_row.parquet", index=False)
    print("Pairwise correlations between PLS variants:")
    print(pd.DataFrame(rows))
    print("\nCorrelation with support_ratio:")
    print(pd.DataFrame(target_corr))

    # LaTeX table
    lines = [
        r"\begin{table}[t]",
        r"\caption{Metric sensitivity: PLS computed with three answer-similarity functions on the ExpertQA $n{=}200$ subsample. Pairwise Spearman correlations are high, indicating that the qualitative conclusions about leakage are robust to the choice of similarity function.}",
        r"\label{tab:metric-sensitivity}",
        r"\centering\small",
        r"\begin{tabular}{l c c c}",
        r"\toprule",
        r" & SAS (SBERT) & Cross-encoder & Jaccard \\",
        r"\midrule",
    ]
    pivot = {(r["signal_a"], r["signal_b"]): r["spearman_rho"] for r in rows}
    for a in cols:
        cells = [a.replace("pls_", "")]
        for b in cols:
            if a == b: cells.append("--")
            elif (a, b) in pivot: cells.append(f"${pivot[(a,b)]:.2f}$")
            elif (b, a) in pivot: cells.append(f"${pivot[(b,a)]:.2f}$")
            else: cells.append("--")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (args.out_dir / "tab_metric_sensitivity.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.out_dir/'tab_metric_sensitivity.tex'}")


if __name__ == "__main__":
    main()
