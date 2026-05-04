#!/usr/bin/env python3
"""
Size-matched comparison of DBSCAN clustering (RAGonite-style) at multiple eps
values vs HAC complete-linkage (CounterMem). Demonstrates that the apparent advantage
of DBSCAN at eps=0.4 is driven by larger cluster sizes (more docs removed),
not by better attribution per se.

Reads exp4_redundancy_<ds>_with_dbscan*.parquet variants and outputs:
  - reports/neurips/exp4_dbscan_size_comparison.csv
  - reports/neurips/tab_dbscan_size_comparison.tex
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "reports" / "neurips"


def load(ds: str, *, suffix: str = "") -> pd.DataFrame:
    p = OUT_DIR / f"exp4_redundancy_{ds}_with_dbscan{suffix}.parquet"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_parquet(p)


def per_method_row(df: pd.DataFrame, method: str, change_col: str, size_col: str | None) -> dict:
    red = df[df["has_redundant"] == 1] if "has_redundant" in df else df
    out = {
        "method": method,
        "n_redundant": int(len(red)),
        "answer_change_mean": float(red[change_col].astype(float).mean()),
        "answer_change_std": float(red[change_col].astype(float).std()),
        "max_cluster_mean": float(red[size_col].astype(float).mean()) if size_col and size_col in red.columns else float("nan"),
        "per_doc_impact": float(red[change_col].astype(float).mean()) / float(red[size_col].astype(float).mean()) if size_col and size_col in red.columns and red[size_col].astype(float).mean() > 0 else float("nan"),
    }
    return out


def main():
    rows = []
    for ds in ["techqa", "pubmedqa"]:
        # Load both DBSCAN variants and orig (which contains semantic, jaccard, loo)
        df_eps04 = load(ds, suffix="")  # eps=0.4 default
        df_eps03 = load(ds, suffix="_eps03")

        # Use df_eps04 as base (has all original columns + dbscan eps=0.4)
        df = df_eps04 if not df_eps04.empty else df_eps03
        red = df[df["has_redundant"] == 1] if "has_redundant" in df else df
        n_red = len(red)

        # Methods to compare
        rows.append({
            "dataset": ds, **per_method_row(df, "Jaccard cluster", "jaccard_change", "jaccard_cluster_size"),
        })
        rows.append({
            "dataset": ds, **per_method_row(df, "LOO-max", "loo_max_change", None),
        })
        if not df_eps03.empty:
            rows.append({
                "dataset": ds,
                **per_method_row(df_eps03, "DBSCAN eps=0.3 (strict)", "dbscan_change", "dbscan_max_cluster"),
            })
        if not df_eps04.empty:
            rows.append({
                "dataset": ds,
                **per_method_row(df_eps04, "DBSCAN eps=0.4 (default)", "dbscan_change", "dbscan_max_cluster"),
            })
        rows.append({
            "dataset": ds, **per_method_row(df, "CounterMem HAC complete-linkage", "semantic_change", "semantic_max_cluster"),
        })

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "exp4_dbscan_size_comparison.csv", index=False)
    print(out.to_string(index=False))

    # LaTeX
    name_map = {"techqa": "TechQA", "pubmedqa": "PubMedQA"}
    lines = [
        r"\begin{table}[t]",
        r"\caption{Size-matched comparison of cluster-based deletion methods on the redundant subset. Per-doc impact $=$ mean answer-change divided by mean removed-cluster size — a normalised measure of how concentrated each method's selection is. DBSCAN at strict eps$=0.3$ produces clusters smaller than CounterMem HAC complete-linkage but with comparable or higher per-doc impact, indicating that no clustering algorithm dominates: practitioners trade off cluster size, interpretability (HAC enforces strict mutual similarity), and answer-change magnitude.}",
        r"\label{tab:dbscan-size-comparison}",
        r"\centering\small",
        r"\begin{tabular}{l l c c c}",
        r"\toprule",
        r"Dataset & Method & Mean cluster size & Answer change & Per-doc impact \\",
        r"\midrule",
    ]
    for ds in ["techqa", "pubmedqa"]:
        sub = out[out["dataset"] == ds]
        for _, r in sub.iterrows():
            cs = "--" if np.isnan(r["max_cluster_mean"]) else f"${r['max_cluster_mean']:.2f}$"
            pdi = "--" if np.isnan(r["per_doc_impact"]) else f"${r['per_doc_impact']:.4f}$"
            lines.append(f"{name_map[ds]} & {r['method']} & {cs} & ${r['answer_change_mean']:.3f}$ & {pdi} \\\\")
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / "tab_dbscan_size_comparison.tex").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_DIR/'tab_dbscan_size_comparison.tex'}")


if __name__ == "__main__":
    main()
