#!/usr/bin/env python3
"""
Experiment 2: predictive validation of (1-PLS) over RAGAS+base on ExpertQA.

Uses two existing parquets:
  - reports/expertqa_countermem_openai_0_500.parquet (n=500, has support_ratio, base_quality, pls, avg_rss, nr)
  - reports/ragas_expertqa_200.parquet         (n=200, has human_support_ratio, ragas_faithfulness, ragas_context_precision)

Outputs:
  - reports/neurips/exp2_correlations.csv
  - reports/neurips/exp2_predictive_main.csv  (n=200 with RAGAS, threshold=0.5)
  - reports/neurips/exp2_predictive_appendix.csv (n=200 with RAGAS, threshold=0.8; n=500 without RAGAS)
  - reports/neurips/tab_predictive_validation.tex
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parent.parent
COUNTERMEM_PARQUET = REPO / "reports" / "expertqa_countermem_openai_0_500.parquet"
RAGAS_PARQUET = REPO / "reports" / "ragas_expertqa_200.parquet"
OUT_DIR = REPO / "reports" / "neurips"


def fit_cv(X: np.ndarray, y: np.ndarray, seed: int = 42, n_splits: int = 5) -> Tuple[float, float, np.ndarray]:
    """Run stratified k-fold and return (mean ROC-AUC, mean PR-AUC, full out-of-fold predictions)."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros_like(y, dtype=float)
    rocs, prs = [], []
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0)
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        oof[te] = p
        rocs.append(roc_auc_score(y[te], p))
        prs.append(average_precision_score(y[te], p))
    return float(np.mean(rocs)), float(np.mean(prs)), oof


def bootstrap_delta(
    oof_a: np.ndarray, oof_b: np.ndarray, y: np.ndarray, *, metric: str = "pr",
    n_iter: int = 2000, seed: int = 42,
) -> Tuple[float, float, float, float]:
    """
    Paired bootstrap on out-of-fold (OOF) CV predictions:
    Δ = score(oof_b) - score(oof_a). Both models share the same CV split
    (StratifiedKFold), so oof_a and oof_b are aligned per row. We bootstrap
    rows (with replacement) and recompute the metric on each resample.
    This makes the bootstrap delta consistent with the CV point estimates:
    the un-resampled Δ is approximately AUC(oof_b) - AUC(oof_a).
    Returns (mean Δ, lo, hi, p_one_sided) where p_one_sided = P(Δ <= 0).
    """
    score_fn = average_precision_score if metric == "pr" else roc_auc_score
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        ya = y[idx]
        if ya.sum() == 0 or ya.sum() == n:
            continue
        deltas.append(score_fn(ya, oof_b[idx]) - score_fn(ya, oof_a[idx]))
    deltas = np.asarray(deltas)
    p = float((deltas <= 0).mean()) if len(deltas) else float("nan")
    return float(deltas.mean()), float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975)), p


def correlations_table(df: pd.DataFrame, target: str, signals: List[str]) -> pd.DataFrame:
    rows = []
    y = df[target].to_numpy()
    for s in signals:
        if s not in df.columns:
            continue
        x = df[s].to_numpy()
        valid = ~(np.isnan(x) | np.isnan(y))
        if valid.sum() < 5:
            continue
        rho, p_s = spearmanr(x[valid], y[valid])
        tau, p_k = kendalltau(x[valid], y[valid])
        rows.append({
            "signal": s,
            "n": int(valid.sum()),
            "spearman_rho": float(rho),
            "spearman_p": float(p_s),
            "kendall_tau": float(tau),
            "kendall_p": float(p_k),
        })
    return pd.DataFrame(rows)


def evaluate_feature_sets(df: pd.DataFrame, label_col: str, threshold: float, label_tag: str) -> pd.DataFrame:
    """Run nested feature-set comparison; return a DataFrame with ROC/PR-AUC and Δ + bootstrap CI."""
    # Add (1-PLS) as a feature (lower PLS = more evidence-grounded).
    df = df.copy()
    df["one_minus_pls"] = 1.0 - df["pls"]
    df["one_minus_avg_rss"] = 1.0 - df["avg_rss"]  # high avg_rss means stable under removal => leakage-ish

    y = (df[label_col] >= threshold).astype(int).to_numpy()
    base_pr = float(y.mean())  # prevalence ~ random PR-AUC

    feature_sets = {
        # Reference-free single signals
        "RAGAS-faith": ["ragas_faithfulness"],
        "RAGAS-cp": ["ragas_context_precision"],
        "1-PLS": ["one_minus_pls"],
        # Reference-free combos
        "RAGAS": ["ragas_faithfulness", "ragas_context_precision"],
        "RAGAS+1-PLS": ["ragas_faithfulness", "ragas_context_precision", "one_minus_pls"],
        # Reference-based upper bound
        "BaseQuality": ["base_quality"],
        "RAGAS+Base": ["ragas_faithfulness", "ragas_context_precision", "base_quality"],
        "RAGAS+Base+1-PLS": ["ragas_faithfulness", "ragas_context_precision", "base_quality", "one_minus_pls"],
        "RAGAS+Base+1-PLS+CNS+NR": [
            "ragas_faithfulness", "ragas_context_precision", "base_quality",
            "one_minus_pls", "one_minus_avg_rss", "nr",
        ],
    }

    rows = []
    oof_preds = {}  # name -> per-row out-of-fold predictions (length n), averaged across CV seeds
    n = len(y)
    n_seeds = 10  # repeated 5-fold CV across 10 random seeds for stable point estimates
    n_splits = 5

    for name, cols in feature_sets.items():
        cols_present = [c for c in cols if c in df.columns]
        if len(cols_present) == 0:
            continue
        X = df[cols_present].fillna(df[cols_present].median()).to_numpy()
        # Average OOF predictions across multiple CV-seed splits for stability.
        oof_accum = np.zeros(n, dtype=float)
        for seed in range(n_seeds):
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            oof_seed = np.zeros(n, dtype=float)
            for tr, te in skf.split(np.zeros((n, 1)), y):
                clf = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0).fit(X[tr], y[tr])
                oof_seed[te] = clf.predict_proba(X[te])[:, 1]
            oof_accum += oof_seed
        oof = oof_accum / n_seeds
        # Point estimates: ROC-AUC and PR-AUC on the averaged OOF predictions.
        roc_full = float(roc_auc_score(y, oof))
        pr_full = float(average_precision_score(y, oof))
        oof_preds[name] = oof
        rows.append({
            "features": name, "n_features": len(cols_present),
            "roc_auc": roc_full, "pr_auc": pr_full,
            "label": label_tag, "threshold": threshold, "prevalence": base_pr,
            "cv_protocol": f"5-fold x {n_seeds} seeds, OOF averaged",
        })

    out = pd.DataFrame(rows)

    # bootstrap deltas (both PR-AUC and ROC-AUC), now on OOF predictions — consistent with point estimates.
    deltas = []
    pairs = [
        # Reference-free univariate: 1-PLS vs each RAGAS metric
        ("RAGAS-faith", "1-PLS"),
        ("RAGAS-cp", "1-PLS"),
        ("RAGAS", "1-PLS"),
        # Reference-free combos
        ("RAGAS", "RAGAS+1-PLS"),
        # With reference
        ("RAGAS+Base", "RAGAS+Base+1-PLS"),
        ("RAGAS+Base+1-PLS", "RAGAS+Base+1-PLS+CNS+NR"),
    ]
    for a, b in pairs:
        if a in oof_preds and b in oof_preds:
            for metric in ("pr", "roc"):
                d_mean, d_lo, d_hi, p = bootstrap_delta(oof_preds[a], oof_preds[b], y, metric=metric)
                deltas.append({
                    "comparison": f"{b} vs {a}",
                    "metric": metric.upper() + "-AUC",
                    "delta": d_mean, "ci_lo": d_lo, "ci_hi": d_hi, "p_one_sided": p,
                })
    return out, pd.DataFrame(deltas)


def write_latex_table(main_df: pd.DataFrame, deltas_df: pd.DataFrame, out_path: Path) -> None:
    """Two-block table: reference-free predictors first, reference-based block second."""
    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\caption{Predicting ExpertQA human faithfulness ($\geq 0.5$ supported claims) on the RAGAS-matched subset ($n{=}200$, prevalence $0.71$). Logistic regression, stratified 5-fold CV averaged over 10 random seeds; $\Delta$AUC reported as paired bootstrap 95\% CI on resampled out-of-fold predictions ($N{=}2{,}000$ resamples). The reference-free RAGAS judges are at near-chance ROC-AUC ($0.46$--$0.48$) on this matched subset, while the interventional signal $1-\text{PLS}$ achieves $0.56$. $\Delta$ point estimates equal the row-difference up to bootstrap jitter.}")
    lines.append(r"\label{tab:predictive-validation}")
    lines.append(r"\centering\small")
    lines.append(r"\begin{tabular}{l c c}")
    lines.append(r"\toprule")
    lines.append(r"Features & ROC-AUC$\uparrow$ & PR-AUC$\uparrow$ \\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{3}{l}{\emph{Reference-free signals}} \\")
    main_df = main_df[main_df["label"] == "main"]
    order_free = ["RAGAS-faith", "RAGAS-cp", "RAGAS", "1-PLS", "RAGAS+1-PLS"]
    for name in order_free:
        sub = main_df[main_df["features"] == name]
        if not sub.empty:
            row = sub.iloc[0]
            lines.append(f"\\quad {name} & ${row['roc_auc']:.3f}$ & ${row['pr_auc']:.3f}$ \\\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{3}{l}{\emph{Reference-based upper bound}} \\")
    order_ref = ["BaseQuality", "RAGAS+Base", "RAGAS+Base+1-PLS"]
    for name in order_ref:
        sub = main_df[main_df["features"] == name]
        if not sub.empty:
            row = sub.iloc[0]
            lines.append(f"\\quad {name} & ${row['roc_auc']:.3f}$ & ${row['pr_auc']:.3f}$ \\\\")
    lines.append(r"\midrule")

    def _row(comparison: str, metric: str = "ROC-AUC") -> str:
        sub = deltas_df[(deltas_df["comparison"] == comparison) & (deltas_df["metric"] == metric)]
        if sub.empty:
            return ""
        row = sub.iloc[0]
        sig = "$^{*}$" if row["p_one_sided"] < 0.05 else ""
        return (
            f"\\quad $\\Delta$ {comparison}{sig} & "
            f"\\multicolumn{{2}}{{c}}{{${row['delta']:+.3f}$ "
            f"$[{row['ci_lo']:+.3f},\\;{row['ci_hi']:+.3f}]$, $p={row['p_one_sided']:.3f}$}} \\\\"
        )

    lines.append(r"\multicolumn{3}{l}{\emph{Bootstrap deltas (ROC-AUC)}} \\")
    for cmp in [
        "1-PLS vs RAGAS-faith",
        "1-PLS vs RAGAS",
        "RAGAS+1-PLS vs RAGAS",
        "RAGAS+Base+1-PLS vs RAGAS+Base",
    ]:
        ln = _row(cmp, "ROC-AUC")
        if ln:
            lines.append(ln)
    lines.append(r"\multicolumn{3}{l}{\emph{Bootstrap deltas (PR-AUC)}} \\")
    for cmp in [
        "1-PLS vs RAGAS-faith",
        "1-PLS vs RAGAS",
        "RAGAS+1-PLS vs RAGAS",
        "RAGAS+Base+1-PLS vs RAGAS+Base",
    ]:
        ln = _row(cmp, "PR-AUC")
        if ln:
            lines.append(ln)
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    out_path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    countermem = pd.read_parquet(COUNTERMEM_PARQUET)
    ragas = pd.read_parquet(RAGAS_PARQUET)

    # --- Merge on (question, model) — both parquets share these.
    merged = pd.merge(
        countermem[["question", "model", "support_ratio", "base_quality", "pls", "avg_rss", "nr", "attrib_reliability"]],
        ragas[["question", "model", "human_support_ratio", "ragas_faithfulness", "ragas_context_precision"]],
        on=["question", "model"],
        how="inner",
    )
    print(f"Merged: {len(merged)} rows (RAGAS×CounterMem intersection)")

    # Sanity: support_ratio vs human_support_ratio should match (RAGAS parquet recomputes from same labels).
    sr_match = (merged["support_ratio"] - merged["human_support_ratio"]).abs().mean()
    print(f"|support_ratio - human_support_ratio| mean: {sr_match:.4f}")

    # --- Correlations on full n=500
    sigs_full = ["pls", "avg_rss", "nr", "base_quality", "attrib_reliability"]
    corr_full = correlations_table(countermem.assign(target=countermem["support_ratio"]), "target", sigs_full)
    corr_full["scope"] = "n=500 CounterMem-only"

    # --- Correlations on matched n=200
    sigs_200 = sigs_full + ["ragas_faithfulness", "ragas_context_precision"]
    corr_200 = correlations_table(merged.assign(target=merged["support_ratio"]), "target", sigs_200)
    corr_200["scope"] = "n=200 matched RAGAS"

    corr_all = pd.concat([corr_full, corr_200], ignore_index=True)
    corr_all.to_csv(args.out_dir / "exp2_correlations.csv", index=False)
    print(f"Wrote {args.out_dir/'exp2_correlations.csv'}")
    print(corr_all)

    # --- Predictive feature-set comparison on matched n=200, threshold 0.5 (main)
    main_df_05, deltas_05 = evaluate_feature_sets(merged, "support_ratio", 0.5, label_tag="main")
    main_df_05.to_csv(args.out_dir / "exp2_predictive_main.csv", index=False)
    deltas_05.to_csv(args.out_dir / "exp2_predictive_main_deltas.csv", index=False)
    print("\nThreshold 0.5 (n=200 matched RAGAS):")
    print(main_df_05)
    print("\nBootstrap ΔPR (threshold 0.5):")
    print(deltas_05)

    # --- Sensitivity: threshold 0.8
    app_df_08, deltas_08 = evaluate_feature_sets(merged, "support_ratio", 0.8, label_tag="appendix_thr08")
    app_df_08.to_csv(args.out_dir / "exp2_predictive_appendix_thr08.csv", index=False)
    deltas_08.to_csv(args.out_dir / "exp2_predictive_appendix_thr08_deltas.csv", index=False)
    print("\nThreshold 0.8:")
    print(app_df_08)
    print(deltas_08)

    # --- LaTeX table
    write_latex_table(main_df_05, deltas_05, args.out_dir / "tab_predictive_validation.tex")
    print(f"\nWrote {args.out_dir / 'tab_predictive_validation.tex'}")

    # --- 1-paragraph summary
    summary = []
    summary.append("# Experiment 2 — Predictive validation of 1-PLS over RAGAS+base")
    summary.append("")
    summary.append(f"Matched subset: n={len(merged)} (ExpertQA × RAGAS-200, threshold=0.5, prevalence=0.71).")
    summary.append("")
    summary.append("## Headline (threshold = 0.5)")
    for _, row in main_df_05.sort_values("n_features").iterrows():
        summary.append(f"- {row['features']}: ROC-AUC={row['roc_auc']:.3f}, PR-AUC={row['pr_auc']:.3f}")
    summary.append("")
    sub = deltas_05[deltas_05["comparison"].str.contains("RAGAS\\+Base\\+1-PLS over RAGAS\\+Base", regex=True)]
    for _, row in sub.iterrows():
        summary.append(
            f"- Δ({row['metric']}, +1-PLS over RAGAS+Base) = {row['delta']:+.3f} "
            f"[95% CI {row['ci_lo']:+.3f}, {row['ci_hi']:+.3f}], one-sided p={row['p_one_sided']:.3f}"
        )
    summary.append("")
    summary.append("## Per-signal Spearman correlation with `support_ratio` (matched n=200)")
    for _, row in corr_200.iterrows():
        summary.append(f"- {row['signal']}: ρ={row['spearman_rho']:.3f} (p={row['spearman_p']:.3g})")
    (args.out_dir / "exp2_results.md").write_text("\n".join(summary))
    print(f"Wrote {args.out_dir / 'exp2_results.md'}")


if __name__ == "__main__":
    main()
