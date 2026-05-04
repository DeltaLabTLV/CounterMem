#!/usr/bin/env python3
"""
Experiment 2 extras (offline, no API):
  (A) Spearman correlation of OOF predictions with continuous support_ratio (threshold-free).
  (B) Bootstrap CI for univariate 1-PLS / base_quality / RAGAS ROC-AUC on full n=500.

(A) lets us avoid the binarization choice (0.5 vs 0.8), and (B) leverages the full
ExpertQA CounterMem sample (no RAGAS) for a stronger univariate claim.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parent.parent
COUNTERMEM_PARQUET = REPO / "reports" / "expertqa_countermem_openai_0_500.parquet"
RAGAS_PARQUET = REPO / "reports" / "ragas_expertqa_200.parquet"
OUT_DIR = REPO / "reports" / "neurips"


def repeated_cv_oof(X: np.ndarray, y: np.ndarray, n_seeds: int = 10) -> np.ndarray:
    """5-fold CV averaged across n_seeds random seeds; returns mean OOF predictions."""
    n = len(y)
    oof_accum = np.zeros(n)
    for seed in range(n_seeds):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(n)
        for tr, te in skf.split(np.zeros((n, 1)), y):
            clf = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0).fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        oof_accum += oof
    return oof_accum / n_seeds


def bootstrap_auc(scores: np.ndarray, y: np.ndarray, *, n_iter: int = 2000, seed: int = 42) -> dict:
    """Bootstrap-rows CI for ROC-AUC and PR-AUC of a single score vs binary y."""
    rng = np.random.default_rng(seed)
    n = len(y)
    rocs, prs = [], []
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        ya = y[idx]
        if ya.sum() in (0, n):
            continue
        rocs.append(roc_auc_score(ya, scores[idx]))
        prs.append(average_precision_score(ya, scores[idx]))
    rocs, prs = np.asarray(rocs), np.asarray(prs)
    return {
        "roc_auc_mean": float(rocs.mean()),
        "roc_auc_ci_lo": float(np.quantile(rocs, 0.025)),
        "roc_auc_ci_hi": float(np.quantile(rocs, 0.975)),
        "pr_auc_mean": float(prs.mean()),
        "pr_auc_ci_lo": float(np.quantile(prs, 0.025)),
        "pr_auc_ci_hi": float(np.quantile(prs, 0.975)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    countermem = pd.read_parquet(COUNTERMEM_PARQUET)
    ragas = pd.read_parquet(RAGAS_PARQUET)
    merged = pd.merge(
        countermem[["question", "model", "support_ratio", "base_quality", "pls", "avg_rss", "nr"]],
        ragas[["question", "model", "ragas_faithfulness", "ragas_context_precision"]],
        on=["question", "model"], how="inner",
    )

    # Add (1-PLS) feature
    for df_ in (countermem, merged):
        df_["one_minus_pls"] = 1.0 - df_["pls"]

    # ============ (A) Threshold-free analysis on matched n=200 ============
    feature_sets = {
        "RAGAS-faith": ["ragas_faithfulness"],
        "RAGAS-cp": ["ragas_context_precision"],
        "1-PLS": ["one_minus_pls"],
        "RAGAS combined": ["ragas_faithfulness", "ragas_context_precision"],
        "RAGAS+1-PLS": ["ragas_faithfulness", "ragas_context_precision", "one_minus_pls"],
        "BaseQuality (ref)": ["base_quality"],
        "RAGAS+Base+1-PLS": ["ragas_faithfulness", "ragas_context_precision", "base_quality", "one_minus_pls"],
    }
    y_bin = (merged["support_ratio"] >= 0.5).astype(int).to_numpy()
    y_continuous = merged["support_ratio"].to_numpy()

    rows_a = []
    for name, cols in feature_sets.items():
        X = merged[cols].fillna(merged[cols].median()).to_numpy()
        oof = repeated_cv_oof(X, y_bin, n_seeds=10)
        rho, p = spearmanr(oof, y_continuous)
        # Bootstrap CI for Spearman ρ
        rng = np.random.default_rng(42)
        rhos = []
        for _ in range(2000):
            idx = rng.integers(0, len(oof), size=len(oof))
            r, _ = spearmanr(oof[idx], y_continuous[idx])
            rhos.append(r)
        rhos = np.asarray(rhos)
        rows_a.append({
            "features": name,
            "spearman_rho": float(rho),
            "spearman_p": float(p),
            "ci_lo": float(np.quantile(rhos, 0.025)),
            "ci_hi": float(np.quantile(rhos, 0.975)),
        })
    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(OUT_DIR / "exp2_extra_threshold_free.csv", index=False)
    print("=== (A) Threshold-free Spearman correlation of OOF predictions vs continuous support_ratio (n=200) ===")
    print(df_a.to_string(index=False))

    # ============ (B) Univariate AUC bootstrap on full n=500 ============
    y_full = (countermem["support_ratio"] >= 0.5).astype(int).to_numpy()
    rows_b = []
    for name, col in [("1-PLS", "one_minus_pls"), ("base_quality", "base_quality"),
                      ("avg_rss", "avg_rss"), ("nr", "nr")]:
        scores = countermem[col].fillna(countermem[col].median()).to_numpy()
        if name == "1-PLS":
            # Already 1-PLS in column "one_minus_pls"
            pass
        res = bootstrap_auc(scores, y_full)
        rows_b.append({"signal": name, "n": len(scores), **res})
    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(OUT_DIR / "exp2_extra_n500_univariate.csv", index=False)
    print()
    print("=== (B) Univariate ROC-AUC and PR-AUC with 95% bootstrap CI on full ExpertQA n=500 ===")
    print(df_b.to_string(index=False))

    # ============ Export both as a small LaTeX appendix table ============
    lines = [
        r"\begin{table}[t]",
        r"\caption{Additional Exp 2 analyses. \emph{(A)} Threshold-free Spearman correlation between out-of-fold logistic-regression predictions and continuous \texttt{support\_ratio} on the RAGAS-matched subset ($n{=}200$). \emph{(B)} Univariate ROC-AUC / PR-AUC of single signals on the full ExpertQA CounterMem sample ($n{=}500$, no RAGAS), with paired-row bootstrap 95\% CIs ($N{=}2{,}000$).}",
        r"\label{tab:exp2-extras}",
        r"\centering\small",
        r"\begin{tabular}{l c c}",
        r"\toprule",
        r"\multicolumn{3}{l}{\emph{(A) Threshold-free correlation, $n{=}200$ matched RAGAS}} \\",
        r"Predictor & Spearman $\rho$ & 95\% CI \\",
        r"\midrule",
    ]
    for _, r in df_a.iterrows():
        lines.append(f"{r['features']} & ${r['spearman_rho']:+.3f}$ & $[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]$ \\\\")
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{3}{l}{\emph{(B) Univariate AUC on full $n{=}500$}} \\")
    lines.append(r"Signal & ROC-AUC [95\% CI] & PR-AUC [95\% CI] \\")
    lines.append(r"\midrule")
    for _, r in df_b.iterrows():
        lines.append(
            f"{r['signal']} & ${r['roc_auc_mean']:.3f}$ $[{r['roc_auc_ci_lo']:.3f}, {r['roc_auc_ci_hi']:.3f}]$ & "
            f"${r['pr_auc_mean']:.3f}$ $[{r['pr_auc_ci_lo']:.3f}, {r['pr_auc_ci_hi']:.3f}]$ \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / "tab_exp2_extras.tex").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_DIR/'tab_exp2_extras.tex'}")


if __name__ == "__main__":
    main()
