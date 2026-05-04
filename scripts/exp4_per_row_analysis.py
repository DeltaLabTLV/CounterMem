#!/usr/bin/env python3
"""
Exp 4 per-row analysis: where does Semantic-cluster (CounterMem HAC) differ most from
DBSCAN, Delete-1, LOO-max?

For each (dataset × variant), we compute:
  - per-row Δ = (semantic_change - variant_change)
  - Examples where semantic > variant by big margin (cases where CounterMem "finds more")
  - Examples where variant > semantic (cases where CounterMem misses something)
  - Correlation between cluster-size and Δ
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "reports" / "neurips"


def main():
    rows = []
    for ds in ["techqa", "pubmedqa"]:
        path = OUT_DIR / f"exp4_redundancy_{ds}_with_dbscan.parquet"
        df = pd.read_parquet(path)
        red = df[df["has_redundant"] == 1].copy() if "has_redundant" in df else df.copy()
        n = len(red)

        # For each baseline, compute pairwise Δ vs semantic
        for col, label in [
            ("del1_change", "Delete-1"),
            ("loo_max_change", "LOO-max"),
            ("jaccard_change", "Jaccard cluster"),
            ("dbscan_change", "DBSCAN eps=0.4"),
        ]:
            if col not in red.columns: continue
            delta = red["semantic_change"].astype(float) - red[col].astype(float)
            n_semantic_wins = int((delta > 0.05).sum())  # semantic at least 0.05 better
            n_variant_wins = int((delta < -0.05).sum())  # variant at least 0.05 better
            n_tie = int((delta.abs() <= 0.05).sum())
            rows.append({
                "dataset": ds,
                "n_red": n,
                "comparison": f"semantic vs {label}",
                "mean_delta": float(delta.mean()),
                "n_semantic_better": n_semantic_wins,
                "n_variant_better": n_variant_wins,
                "n_tie_within_0.05": n_tie,
            })
    out = pd.DataFrame(rows)
    out.to_csv(OUT_DIR / "exp4_per_row_breakdown.csv", index=False)
    print(out.to_string(index=False))

    # Subgroup analysis: does cluster size predict where CounterMem wins?
    print("\n=== Cluster size vs CounterMem-vs-DBSCAN win pattern ===")
    for ds in ["techqa", "pubmedqa"]:
        path = OUT_DIR / f"exp4_redundancy_{ds}_with_dbscan.parquet"
        df = pd.read_parquet(path)
        red = df[df["has_redundant"] == 1].copy()
        red["delta_sem_vs_dbscan"] = red["semantic_change"].astype(float) - red["dbscan_change"].astype(float)
        red["semantic_max_cluster"] = red["semantic_max_cluster"].astype(float)
        red["dbscan_max_cluster"] = red["dbscan_max_cluster"].astype(float)
        # When DBSCAN merges MORE than semantic, does it win?
        red["dbscan_minus_semantic_size"] = red["dbscan_max_cluster"] - red["semantic_max_cluster"]
        from scipy.stats import spearmanr
        rho, p = spearmanr(red["dbscan_minus_semantic_size"], red["delta_sem_vs_dbscan"])
        print(f"{ds}: Spearman ρ(dbscan_size - semantic_size, semantic_change - dbscan_change) = {rho:.3f}, p={p:.3f}")
        # Buckets
        for q in [(0,), (1,), (2, 100)]:
            if len(q) == 1:
                m = red["dbscan_minus_semantic_size"] == q[0]
                tag = f"=={q[0]}"
            else:
                m = (red["dbscan_minus_semantic_size"] >= q[0])
                tag = f">={q[0]}"
            sub = red[m]
            if len(sub) < 3: continue
            print(f"  dbscan_size - semantic_size {tag}: n={len(sub)}, mean Δ(sem - dbscan) = {sub['delta_sem_vs_dbscan'].mean():+.3f}")


if __name__ == "__main__":
    main()
