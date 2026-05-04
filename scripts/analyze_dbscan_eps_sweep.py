#!/usr/bin/env python3
"""
Build DBSCAN eps-sweep curve: answer change vs cluster size, with CounterMem HAC point overlaid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import json

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "reports" / "neurips"


def main():
    rows = []
    eps_map = {"_eps02": 0.25, "_eps03": 0.35, "": 0.4, "_eps04": 0.45, "_eps05": 0.5}
    for ds in ["techqa", "pubmedqa"]:
        for tag, eps in eps_map.items():
            p = OUT_DIR / f"exp4_redundancy_{ds}_with_dbscan{tag}.parquet"
            if not p.exists(): continue
            df = pd.read_parquet(p)
            red = df[df["has_redundant"] == 1]
            n = len(red)
            if "dbscan_change" not in red.columns or red["dbscan_change"].notna().sum() == 0:
                continue
            change = red["dbscan_change"].astype(float).mean()
            cluster = red["dbscan_max_cluster"].astype(float).mean()
            rows.append({"dataset": ds, "method": "DBSCAN",
                         "eps": eps, "max_cluster": cluster, "answer_change": change, "n": n})
        # Add CounterMem HAC point (use any DBSCAN parquet, semantic columns are same)
        df = pd.read_parquet(OUT_DIR / f"exp4_redundancy_{ds}_with_dbscan.parquet")
        red = df[df["has_redundant"] == 1]
        rows.append({"dataset": ds, "method": "CounterMem HAC",
                     "eps": float("nan"),
                     "max_cluster": float(red["semantic_max_cluster"].astype(float).mean()),
                     "answer_change": float(red["semantic_change"].astype(float).mean()),
                     "n": len(red)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "exp4_dbscan_eps_sweep.csv", index=False)
    print(out.to_string(index=False))

    # LaTeX
    lines = [
        r"\begin{table}[t]",
        r"\caption{DBSCAN eps sweep on the redundant subset. Answer change tracks cluster size monotonically; CounterMem HAC complete-linkage falls on this trend, indicating no clustering algorithm is uniquely ``better'' --- the trade-off is between cluster-size and interpretability (HAC enforces strict mutual similarity within clusters).}",
        r"\label{tab:dbscan-eps-sweep}",
        r"\centering\small",
        r"\begin{tabular}{l l c c c}",
        r"\toprule",
        r"Dataset & Method & eps & Max-cluster (mean) & Answer change \\",
        r"\midrule",
    ]
    name_map = {"techqa": "TechQA", "pubmedqa": "PubMedQA"}
    for ds in ["techqa", "pubmedqa"]:
        sub = out[out["dataset"] == ds].sort_values("max_cluster")
        for _, r in sub.iterrows():
            method = r["method"]
            eps = "--" if np.isnan(r["eps"]) else f"${r['eps']:.2f}$"
            cluster = f"${r['max_cluster']:.2f}$"
            change = f"${r['answer_change']:.3f}$"
            highlight = r"\textbf{" if method == "CounterMem HAC" else ""
            close = "}" if method == "CounterMem HAC" else ""
            lines.append(f"{name_map[ds]} & {highlight}{method}{close} & {eps} & {cluster} & {change} \\\\")
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / "tab_dbscan_eps_sweep.tex").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_DIR/'tab_dbscan_eps_sweep.tex'}")


if __name__ == "__main__":
    main()
