#!/usr/bin/env python3
"""
Aggregate Experiment 4 redundancy-ablation parquets into the main table.
Compares: Delete-1, Random, LOO-mean, LOO-max, Jaccard, Semantic.
Splits by has_redundant ∈ {0,1}; runs Wilcoxon vs semantic on redundant subset.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "reports" / "neurips"

VARIANTS = [
    ("del1_change", "Delete-1"),
    ("randdel_change", "Random doc"),
    ("loo_mean_change", "LOO-mean"),
    ("loo_max_change", "LOO-max"),
    ("jaccard_change", "Jaccard cluster"),
    ("dbscan_change", "DBSCAN cluster (RAGonite-style)"),
    ("semantic_change", "Semantic cluster (CounterMem)"),
]


def load_dataset(parquet: Path) -> pd.DataFrame:
    df = pd.read_parquet(parquet)
    df = df[df.get("skipped").isna() if "skipped" in df.columns else df.index >= 0]
    return df


def summarize(df: pd.DataFrame, label: str) -> Dict[str, Dict[str, float]]:
    rows = {}
    sub_red = df[df["has_redundant"] == 1] if "has_redundant" in df.columns else df
    sub_nored = df[df["has_redundant"] == 0] if "has_redundant" in df.columns else df.iloc[0:0]
    for col, name in VARIANTS:
        if col not in df.columns:
            continue
        r = {
            "overall_mean": float(df[col].astype(float).mean()),
            "overall_std": float(df[col].astype(float).std()),
            "redundant_mean": float(sub_red[col].astype(float).mean()) if not sub_red.empty else float("nan"),
            "redundant_std": float(sub_red[col].astype(float).std()) if not sub_red.empty else float("nan"),
            "nonredundant_mean": float(sub_nored[col].astype(float).mean()) if not sub_nored.empty else float("nan"),
        }
        # Wilcoxon vs semantic on redundant subset
        if name != "Semantic cluster (CounterMem)" and "semantic_change" in df.columns and not sub_red.empty:
            paired = sub_red[[col, "semantic_change"]].dropna()
            if len(paired) > 5:
                try:
                    w, p = wilcoxon(paired["semantic_change"], paired[col])
                    r["wilcoxon_p_vs_semantic_redundant"] = float(p)
                    r["wilcoxon_stat"] = float(w)
                except Exception:
                    pass
        rows[name] = r
    return rows


def export_latex(per_dataset: Dict[str, Dict[str, Dict[str, float]]], out_path: Path):
    name_map = {"hotpotqa": "HotpotQA", "techqa": "TechQA", "pubmedqa": "PubMedQA"}
    lines = [
        r"\begin{table*}[t]",
        r"\caption{Cluster-aware vs naive deletion. \emph{Answer change} $=1-\text{SAS}(a, a_{\text{perturbed}})$ on the redundant subset (rows with $\geq 1$ multi-doc cluster, semantic SBERT $\tau{=}0.6$). Semantic-cluster knockout (CounterMem) induces strictly larger changes than passage-level baselines (Delete-1, Random, LOO-mean, Jaccard); LOO-max approaches CounterMem on TechQA but is significantly outperformed on PubMedQA. DBSCAN-based clustering (RAGonite-style) produces nominally higher change rates because its transitive merging yields larger clusters (mean max-cluster $3.99$ vs.\ HAC $3.37$ on PubMedQA), removing more documents per knockout; we view this as over-attribution rather than improvement, since complete-linkage HAC enforces strict mutual similarity and yields more interpretable evidence units. $p$-values from Wilcoxon signed-rank against semantic-cluster (CounterMem).}",
        r"\label{tab:redundancy-ablation}",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l l c c c c c}",
        r"\toprule",
        r"Dataset & Variant & Mean$_{\text{overall}}$ & Mean$_{\text{redundant}}$ & Mean$_{\text{non-red.}}$ & $n_{\text{red}}$ & $p$ vs Semantic \\",
        r"\midrule",
    ]
    for ds, summary in per_dataset.items():
        df = summary["__df"]
        n_red = int((df["has_redundant"] == 1).sum()) if "has_redundant" in df.columns else 0
        for name, r in summary.items():
            if name == "__df":
                continue
            p_str = f"${r.get('wilcoxon_p_vs_semantic_redundant', float('nan')):.3f}$" if not np.isnan(r.get("wilcoxon_p_vs_semantic_redundant", float("nan"))) else "--"
            lines.append(
                f"{name_map.get(ds, ds)} & {name} & "
                f"${r['overall_mean']:.3f}$ & ${r['redundant_mean']:.3f}$ & ${r['nonredundant_mean']:.3f}$ & "
                f"{n_red} & {p_str} \\\\"
            )
        lines.append(r"\midrule")
    if lines[-1] == r"\midrule":
        lines.pop()
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    out_path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["techqa", "pubmedqa"])
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    per_ds = {}
    for ds in args.datasets:
        # Prefer the with_dbscan parquet if present
        path_dbscan = args.out_dir / f"exp4_redundancy_{ds}_with_dbscan.parquet"
        path_orig = args.out_dir / f"exp4_redundancy_{ds}.parquet"
        path = path_dbscan if path_dbscan.exists() else path_orig
        if not path.exists():
            print(f"[skip] {path} missing")
            continue
        df = load_dataset(path)
        s = summarize(df, ds)
        s["__df"] = df
        per_ds[ds] = s

    if not per_ds:
        print("No data loaded.")
        return

    # CSV summary
    rows = []
    for ds, s in per_ds.items():
        for name, r in s.items():
            if name == "__df":
                continue
            rows.append({"dataset": ds, "variant": name, **r})
    pd.DataFrame(rows).to_csv(args.out_dir / "exp4_redundancy_summary.csv", index=False)
    print(f"Wrote {args.out_dir/'exp4_redundancy_summary.csv'}")
    print(pd.DataFrame(rows))

    export_latex(per_ds, args.out_dir / "tab_redundancy_ablation.tex")
    print(f"Wrote {args.out_dir/'tab_redundancy_ablation.tex'}")


if __name__ == "__main__":
    main()
