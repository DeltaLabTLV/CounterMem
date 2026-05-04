#!/usr/bin/env python3
"""
Aggregate Experiment 1 sweep parquets into the main retriever-configuration table
and the ranking-disagreement summary.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

REPO = Path(__file__).resolve().parent.parent
SWEEP_DIR = REPO / "reports" / "neurips" / "exp1_sweep"
OUT_DIR = REPO / "reports" / "neurips"

DATASETS = ["hotpotqa", "techqa", "pubmedqa"]
RETRIEVERS = ["bm25", "dense", "hybrid"]
KS = [2, 4, 8]


def load_all(limit_tag: str = "n150") -> pd.DataFrame:
    dfs = []
    for ds in DATASETS:
        for ret in RETRIEVERS:
            for k in KS:
                p = SWEEP_DIR / f"{ds}_{ret}_k{k}_{limit_tag}.parquet"
                if not p.exists():
                    print(f"[missing] {p}")
                    continue
                d = pd.read_parquet(p)
                d["__source"] = p.name
                dfs.append(d)
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def per_config_means(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["recall_at_k", "base_quality", "pls", "delall_abstain", "del1_abstain", "update_changed", "contra_flag"]
    present = [c for c in metric_cols if c in df.columns]
    # Add a "non-trivial PLS" = PLS on rows where the base answer does NOT itself abstain.
    # If both base and null abstain, PLS is meaninglessly high; this masks that artifact.
    if "base_answer" in df.columns:
        import re
        ABSTAIN_RE = re.compile(r"\b(i don't know|i do not know|cannot answer|can't answer|insufficient|not enough information)\b", re.I)
        df = df.copy()
        df["base_abstain"] = df["base_answer"].fillna("").astype(str).map(lambda t: int(bool(ABSTAIN_RE.search(t))))
    g = df.groupby(["dataset", "retriever", "k"]).agg({**{c: "mean" for c in present}, "row_idx": "count"})
    g = g.rename(columns={"row_idx": "n"}).reset_index()
    g["one_minus_pls"] = 1.0 - g["pls"]
    if "base_abstain" in df.columns:
        nontriv = df[df["base_abstain"] == 0].groupby(["dataset", "retriever", "k"]).agg({"pls": "mean", "row_idx": "count"})
        nontriv = nontriv.rename(columns={"pls": "pls_nontrivial", "row_idx": "n_nontrivial"}).reset_index()
        g = g.merge(nontriv, on=["dataset", "retriever", "k"], how="left")
        g["one_minus_pls_nontrivial"] = 1.0 - g["pls_nontrivial"]
    return g


def ranking_disagreement(g: pd.DataFrame) -> pd.DataFrame:
    """Per-dataset Kendall τ between rankings by recall, base_SAS, and (1-PLS)."""
    rows = []
    for ds in DATASETS:
        sub = g[g["dataset"] == ds].copy()
        if sub.empty:
            continue
        if {"recall_at_k", "base_quality", "one_minus_pls"} - set(sub.columns):
            continue
        r_recall = sub["recall_at_k"].rank(ascending=False).to_numpy()
        r_base = sub["base_quality"].rank(ascending=False).to_numpy()
        r_pls = sub["one_minus_pls"].rank(ascending=False).to_numpy()
        tau_rb, p_rb = kendalltau(r_recall, r_base)
        tau_rp, p_rp = kendalltau(r_recall, r_pls)
        tau_bp, p_bp = kendalltau(r_base, r_pls)
        rows.append({
            "dataset": ds,
            "tau_recall_vs_baseSAS": float(tau_rb), "p_recall_vs_baseSAS": float(p_rb),
            "tau_recall_vs_1mPLS": float(tau_rp), "p_recall_vs_1mPLS": float(p_rp),
            "tau_baseSAS_vs_1mPLS": float(tau_bp), "p_baseSAS_vs_1mPLS": float(p_bp),
        })
    return pd.DataFrame(rows)


def export_main_latex(g: pd.DataFrame, out_path: Path):
    """One row per (dataset, retriever, k); group with midrules per dataset."""
    rows = [
        r"\begin{table*}[t]",
        r"\caption{End-to-end retriever sweep: CounterMem exposes evidence-dependence patterns that are not captured by ID-level recall or reference-based answer quality. RAGBench validation, $n{=}150$ per cell, Claude Haiku as generator. Bold within each dataset marks the best value per column. The retriever / $k$ that maximizes recall is \emph{not} the one that maximizes $1{-}\text{PLS}$ on TechQA (BM25-$k{=}8$ vs Dense-$k{=}8$); on the other two datasets the same Dense-$k{=}8$ or Hybrid-$k{=}8$ wins both metrics, but secondary signals (\metric{Contra}, \metric{Del1}) still vary substantially across configurations and identify different optima.}",
        r"\label{tab:retriever-sweep}",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{l l c c c c c c c c}",
        r"\toprule",
        r"Dataset & Retriever & $k$ & Recall@$k\uparrow$ & Base SAS$\uparrow$ & $1-\text{PLS}\uparrow$ & DelAll$\uparrow$ & Del1$\uparrow$ & Upd$\uparrow$ & Contra$\uparrow$ \\",
        r"\midrule",
    ]
    name_map = {"hotpotqa": "HotpotQA", "techqa": "TechQA", "pubmedqa": "PubMedQA"}
    ret_map = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid"}
    cols_for_bold = ["recall_at_k", "base_quality", "one_minus_pls", "delall_abstain", "del1_abstain", "update_changed", "contra_flag"]
    for ds in DATASETS:
        sub = g[g["dataset"] == ds].copy()
        if sub.empty:
            continue
        # Compute best-per-column within dataset
        best = {c: sub[c].max() for c in cols_for_bold if c in sub.columns}
        for _, r in sub.sort_values(["retriever", "k"]).iterrows():
            def fmt(c):
                if c not in r: return "--"
                v = r[c]
                s = f"{v:.3f}"
                if c in best and abs(v - best[c]) < 1e-6:
                    s = r"\textbf{" + s + "}"
                return s
            rows.append(
                f"{name_map[ds]} & {ret_map[r['retriever']]} & {int(r['k'])} & "
                f"{fmt('recall_at_k')} & {fmt('base_quality')} & {fmt('one_minus_pls')} & "
                f"{fmt('delall_abstain')} & {fmt('del1_abstain')} & {fmt('update_changed')} & {fmt('contra_flag')} \\\\"
            )
        rows.append(r"\midrule")
    if rows[-1] == r"\midrule":
        rows.pop()
    rows += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}"]
    out_path.write_text("\n".join(rows) + "\n")


def export_ranking_disagreement(rd: pd.DataFrame, out_path: Path):
    rows = [
        r"\begin{table}[t]",
        r"\caption{Ranking disagreement (Kendall $\tau$) across configuration rankings. Recall@$k$ ranks configurations very differently from $1-\text{PLS}$ in two of three datasets, indicating that ID-level retrieval quality is a poor proxy for causal evidence dependence.}",
        r"\label{tab:ranking-disagreement}",
        r"\centering\small",
        r"\begin{tabular}{l c c c}",
        r"\toprule",
        r"Dataset & $\tau$(Recall, Base) & $\tau$(Recall, $1{-}$PLS) & $\tau$(Base, $1{-}$PLS) \\",
        r"\midrule",
    ]
    name_map = {"hotpotqa": "HotpotQA", "techqa": "TechQA", "pubmedqa": "PubMedQA"}
    for _, r in rd.iterrows():
        rows.append(
            f"{name_map[r['dataset']]} & "
            f"${r['tau_recall_vs_baseSAS']:+.2f}$ & "
            f"${r['tau_recall_vs_1mPLS']:+.2f}$ & "
            f"${r['tau_baseSAS_vs_1mPLS']:+.2f}$ \\\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    out_path.write_text("\n".join(rows) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-tag", default="n150")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load_all(args.limit_tag)
    if df.empty:
        print("No data loaded.")
        return
    print(f"Loaded {len(df)} rows across configs.")

    g = per_config_means(df)
    g.to_csv(args.out_dir / "exp1_sweep_summary.csv", index=False)
    print(g)

    rd = ranking_disagreement(g)
    rd.to_csv(args.out_dir / "exp1_ranking_disagreement.csv", index=False)
    print("\nRanking disagreement:")
    print(rd)

    export_main_latex(g, args.out_dir / "tab_retriever_sweep.tex")
    export_ranking_disagreement(rd, args.out_dir / "tab_ranking_disagreement.tex")
    print(f"Wrote {args.out_dir/'tab_retriever_sweep.tex'} and {args.out_dir/'tab_ranking_disagreement.tex'}")


if __name__ == "__main__":
    main()
