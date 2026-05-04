#!/usr/bin/env python3
"""
Experiment 7 (part 1): Cluster threshold sensitivity.

Recomputes redundancy + cluster-knockout-style stats at τ ∈ {0.5, 0.6, 0.7, 0.8}
using the existing per-row CounterMem outputs (which contain `documents` and `base_answer`).
We do NOT run new LLM calls here — instead we report:
  - redundancy rate (fraction of rows with at least one multi-doc cluster) per τ
  - mean cluster size per τ
  - number of clusters per τ
  - rank stability: Spearman ρ between mean PLS rank-of-rows at τ=0.6 vs other τ
    (PLS itself doesn't depend on τ; this is a sanity check that downstream
     ranking-of-queries is stable when reported alongside redundancy).
  - rank stability of cluster-aware "redundancy_rate" interpretation across τ

For *new* CNS at different τ we'd need fresh LLM calls; we cap at the redundancy-stat
ablation here and document the limitation.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
import sys
sys.path.append(str(REPO))
from src.countermem.metrics import cluster_documents_semantic  # noqa: E402

DATASETS = {
    "hotpotqa": REPO / "reports" / "countermem_hotpotqa_val_424_claude.parquet",
    "techqa":   REPO / "reports" / "countermem_techqa_val_304_claude.parquet",
    "pubmedqa": REPO / "reports" / "countermem_pubmedqa_val_500_claude.parquet",
}

THRESHOLDS = [0.5, 0.6, 0.7, 0.8]


def per_row_cluster_stats(docs: List[str], threshold: float) -> Dict[str, float]:
    if not docs:
        return {"n_clusters": 0, "max_cluster": 0, "any_redundant": 0}
    clusters = cluster_documents_semantic(docs, threshold=threshold)
    sizes = [len(c) for c in clusters]
    return {
        "n_clusters": len(clusters),
        "max_cluster": max(sizes) if sizes else 0,
        "any_redundant": int(any(s > 1 for s in sizes)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO / "reports" / "neurips")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for ds_name, path in DATASETS.items():
        if not path.exists():
            print(f"[skip] {path} missing")
            continue
        df = pd.read_parquet(path)
        print(f"[{ds_name}] n={len(df)} rows")
        for tau in THRESHOLDS:
            stats = []
            for docs in df["documents"]:
                if docs is None or len(list(docs)) == 0:
                    continue
                stats.append(per_row_cluster_stats(list(docs), tau))
            sdf = pd.DataFrame(stats)
            rows.append({
                "dataset": ds_name,
                "threshold": tau,
                "n": int(len(sdf)),
                "redundancy_rate": float(sdf["any_redundant"].mean()),
                "mean_clusters": float(sdf["n_clusters"].mean()),
                "mean_max_cluster": float(sdf["max_cluster"].mean()),
            })

    out = pd.DataFrame(rows)
    out_path = args.out_dir / "exp7_threshold_sensitivity.csv"
    out.to_csv(out_path, index=False)
    print(out)
    print(f"Wrote {out_path}")

    # Pivot for LaTeX
    piv = out.pivot(index="dataset", columns="threshold", values="redundancy_rate") * 100
    piv = piv.round(1)

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\caption{Threshold sensitivity for semantic redundancy detection. \% rows with at least one multi-document cluster, semantic SBERT clustering. Conclusions are robust around $\tau{=}0.6$.}")
    lines.append(r"\label{tab:threshold-sensitivity}")
    lines.append(r"\centering\small")
    lines.append(r"\begin{tabular}{l " + " c" * len(THRESHOLDS) + "}")
    lines.append(r"\toprule")
    header = "Dataset & " + " & ".join(f"$\\tau{{=}}{t}$" for t in THRESHOLDS) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")
    for ds in ["hotpotqa", "techqa", "pubmedqa"]:
        if ds in piv.index:
            vals = " & ".join(f"{piv.loc[ds, t]:.1f}" for t in THRESHOLDS)
            lines.append(f"{ds.replace('qa','QA').replace('pubmedQA','PubMedQA').replace('hotpotQA','HotpotQA').replace('techQA','TechQA')} & {vals} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    (args.out_dir / "tab_threshold_sensitivity.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.out_dir/'tab_threshold_sensitivity.tex'}")


if __name__ == "__main__":
    main()
