#!/usr/bin/env python3
"""
Show that the FULL CounterMem metric set (PLS, RSS/CNS, NR, base_quality, abstain rates)
catches problems that judge-only signals (RAGAS) miss, beyond what 1-PLS alone does.

Three analyses:
  (1) Multi-metric ensemble: how much does adding CNS=1-RSS, NR, etc. on top of
      1-PLS improve predictive power?
  (2) Failure-mode subgroups: which row-level patterns are flagged by CounterMem but
      passed by RAGAS judges (and vice versa)?
  (3) Coverage matrix: 2x2 contingency of RAGAS-pass vs CounterMem-flag, with example
      counts and conditional human-support distributions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parent.parent
COUNTERMEM_PARQUET = REPO / "reports" / "expertqa_countermem_openai_0_500.parquet"
RAGAS_GPT = REPO / "reports" / "ragas_expertqa_200.parquet"
RAGAS_CLAUDE = REPO / "reports" / "neurips" / "ragas_expertqa_200_claude_sonnet.parquet"
OUT_DIR = REPO / "reports" / "neurips"


def repeated_cv_oof(X, y, n_seeds=10):
    n = len(y)
    acc = np.zeros(n)
    for seed in range(n_seeds):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(n)
        for tr, te in skf.split(np.zeros((n, 1)), y):
            clf = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0).fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        acc += oof
    return acc / n_seeds


def boot_delta(oof_a, oof_b, y, *, metric="roc", n_iter=2000, seed=42):
    fn = average_precision_score if metric == "pr" else roc_auc_score
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        ya = y[idx]
        if ya.sum() in (0, n): continue
        deltas.append(fn(ya, oof_b[idx]) - fn(ya, oof_a[idx]))
    deltas = np.asarray(deltas)
    return float(deltas.mean()), float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975)), float((deltas <= 0).mean())


def main():
    countermem = pd.read_parquet(COUNTERMEM_PARQUET)
    ragas_gpt = pd.read_parquet(RAGAS_GPT)
    ragas_claude = pd.read_parquet(RAGAS_CLAUDE)

    # Build full CounterMem feature set on ExpertQA n=500
    countermem["one_minus_pls"] = 1.0 - countermem["pls"]
    countermem["cns_score"] = 1.0 - countermem["avg_rss"]   # CNS = 1-RSS (high CNS = answer changes when redundant cluster removed)
    countermem["one_minus_nr"] = 1.0 - countermem["nr"]      # high (1-NR) = answer changed under noise → noise-sensitive

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ============================
    # (1) Multi-metric ensemble on RAGAS-matched subset
    # ============================
    for judge_name, ragas_df in [("gpt4omini", ragas_gpt), ("claude_sonnet", ragas_claude)]:
        merged = pd.merge(
            countermem[["question", "model", "support_ratio", "base_quality", "pls",
                  "avg_rss", "nr", "one_minus_pls", "cns_score", "one_minus_nr"]],
            ragas_df[["question", "model", "ragas_faithfulness", "ragas_context_precision"]],
            on=["question", "model"], how="inner",
        ).dropna(subset=["ragas_faithfulness", "ragas_context_precision"]).reset_index(drop=True)
        y = (merged["support_ratio"] >= 0.5).astype(int).to_numpy()
        n = len(y)

        feature_sets = {
            "RAGAS combined": ["ragas_faithfulness", "ragas_context_precision"],
            "1-PLS": ["one_minus_pls"],
            "CounterMem full (1-PLS + CNS + NR)": ["one_minus_pls", "cns_score", "nr"],
            "RAGAS + 1-PLS": ["ragas_faithfulness", "ragas_context_precision", "one_minus_pls"],
            "RAGAS + CounterMem full": ["ragas_faithfulness", "ragas_context_precision",
                                  "one_minus_pls", "cns_score", "nr"],
            "BaseQuality (ref)": ["base_quality"],
            "BaseQuality + CounterMem full": ["base_quality", "one_minus_pls", "cns_score", "nr"],
            "RAGAS + Base + CounterMem full": ["ragas_faithfulness", "ragas_context_precision",
                                          "base_quality", "one_minus_pls", "cns_score", "nr"],
        }
        oof_preds = {}
        rows = []
        for name, cols in feature_sets.items():
            X = merged[cols].fillna(merged[cols].median()).to_numpy()
            oof = repeated_cv_oof(X, y, n_seeds=10)
            oof_preds[name] = oof
            roc = float(roc_auc_score(y, oof))
            pr = float(average_precision_score(y, oof))
            rows.append({"features": name, "n_features": len(cols), "roc_auc": roc, "pr_auc": pr})
        df_pe = pd.DataFrame(rows)
        df_pe.to_csv(OUT_DIR / f"exp2_multimetric_{judge_name}.csv", index=False)
        print(f"\n=== Multi-metric ensemble (judge: {judge_name}, n={n}) ===")
        print(df_pe.to_string(index=False))

        # Bootstrap deltas: does adding CNS + NR help?
        pairs = [
            ("1-PLS", "CounterMem full (1-PLS + CNS + NR)"),
            ("RAGAS combined", "RAGAS + CounterMem full"),
            ("BaseQuality (ref)", "BaseQuality + CounterMem full"),
            ("RAGAS + 1-PLS", "RAGAS + CounterMem full"),
        ]
        deltas = []
        for a, b in pairs:
            for metric in ("roc", "pr"):
                d, lo, hi, p = boot_delta(oof_preds[a], oof_preds[b], y, metric=metric)
                deltas.append({"a": a, "b": b, "metric": metric.upper() + "-AUC",
                               "delta": d, "ci_lo": lo, "ci_hi": hi, "p_one_sided": p})
        df_d = pd.DataFrame(deltas)
        df_d.to_csv(OUT_DIR / f"exp2_multimetric_{judge_name}_deltas.csv", index=False)
        print(f"\n  Bootstrap deltas (showing if CounterMem full > base):")
        for _, r in df_d.iterrows():
            sig = "*" if r["p_one_sided"] < 0.05 else ""
            print(f"    {r['b']} vs {r['a']} ({r['metric']}){sig}: {r['delta']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}], p={r['p_one_sided']:.3f}")

    # ============================
    # (2) Subgroup / failure-mode analysis (use Claude-judge for stronger RAGAS reference)
    # ============================
    merged = pd.merge(
        countermem[["question", "model", "support_ratio", "pls", "avg_rss", "nr", "one_minus_pls", "cns_score"]],
        ragas_claude[["question", "model", "ragas_faithfulness", "ragas_context_precision"]],
        on=["question", "model"], how="inner",
    ).dropna(subset=["ragas_faithfulness", "ragas_context_precision"]).reset_index(drop=True)

    # Define "RAGAS pass" (faithfulness ≥ 0.8) and "CounterMem flag" patterns
    merged["ragas_pass"] = ((merged["ragas_faithfulness"] >= 0.8) & (merged["ragas_context_precision"] >= 0.8)).astype(int)
    # CounterMem red-flag: high PLS (high leakage)
    merged["countermem_high_pls"] = (merged["pls"] >= 0.5).astype(int)
    # CounterMem red-flag: high RSS = high stability under removal = redundant or leakage
    merged["countermem_high_rss"] = (merged["avg_rss"] >= 0.5).astype(int)
    # Combined CounterMem red-flag: any of the above
    merged["countermem_flag_any"] = (merged["countermem_high_pls"] | merged["countermem_high_rss"]).astype(int)

    # Truth: human_supported_low (support_ratio < 0.5 = problem)
    merged["human_problem"] = (merged["support_ratio"] < 0.5).astype(int)

    print("\n=== Coverage matrix: RAGAS pass × CounterMem red-flag (judge: Claude-Sonnet) ===")
    cov = pd.crosstab([merged["ragas_pass"], merged["countermem_flag_any"]], merged["human_problem"], margins=True)
    cov.columns = [f"human_problem={c}" if isinstance(c, (int, np.integer)) else c for c in cov.columns]
    print(cov)

    # Compute "captured-by-CounterMem-but-missed-by-RAGAS" rate
    print("\n=== Failure detection: which signals catch which queries? ===")
    n_total = len(merged)
    n_problems = int(merged["human_problem"].sum())
    print(f"Total: {n_total}; queries with human_problem (support_ratio<0.5): {n_problems}")

    # For each "detector", how many problem queries it catches?
    detectors = {
        "RAGAS-faith < 0.8": (merged["ragas_faithfulness"] < 0.8).astype(int),
        "RAGAS-cp < 0.8": (merged["ragas_context_precision"] < 0.8).astype(int),
        "RAGAS-pass-fail (either<0.8)": (1 - merged["ragas_pass"]).astype(int),
        "CounterMem: PLS ≥ 0.5 (high leakage)": merged["countermem_high_pls"],
        "CounterMem: RSS ≥ 0.5 (stable under removal)": merged["countermem_high_rss"],
        "CounterMem combined (any flag)": merged["countermem_flag_any"],
    }
    rows = []
    for name, det in detectors.items():
        # Confusion matrix
        tp = int(((det == 1) & (merged["human_problem"] == 1)).sum())
        fp = int(((det == 1) & (merged["human_problem"] == 0)).sum())
        fn = int(((det == 0) & (merged["human_problem"] == 1)).sum())
        tn = int(((det == 0) & (merged["human_problem"] == 0)).sum())
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        rows.append({
            "detector": name,
            "n_flagged": int(det.sum()),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1,
        })
    df_det = pd.DataFrame(rows)
    df_det.to_csv(OUT_DIR / "exp2_failure_detection.csv", index=False)
    print(df_det.to_string(index=False))

    # ============================
    # (3) Cases where RAGAS passes but human says problem (RAGAS misses) and CounterMem catches
    # ============================
    print("\n=== RAGAS passes but human says problem ===")
    ragas_pass_human_problem = merged[(merged["ragas_pass"] == 1) & (merged["human_problem"] == 1)]
    print(f"  n = {len(ragas_pass_human_problem)} (RAGAS missed)")
    if len(ragas_pass_human_problem) > 0:
        print(f"    of which CounterMem caught: {int(ragas_pass_human_problem['countermem_flag_any'].sum())} ({100*ragas_pass_human_problem['countermem_flag_any'].mean():.1f}%)")

    print("\n=== RAGAS fails but human says OK (RAGAS over-flags) ===")
    ragas_fail_human_ok = merged[(merged["ragas_pass"] == 0) & (merged["human_problem"] == 0)]
    print(f"  n = {len(ragas_fail_human_ok)} (RAGAS over-flagged)")
    if len(ragas_fail_human_ok) > 0:
        print(f"    of which CounterMem also flagged (false positive): {int(ragas_fail_human_ok['countermem_flag_any'].sum())} ({100*ragas_fail_human_ok['countermem_flag_any'].mean():.1f}%)")

    # Save merged with all features for inspection
    merged.to_parquet(OUT_DIR / "exp2_multimetric_merged.parquet", index=False)
    print(f"\nWrote {OUT_DIR/'exp2_multimetric_merged.parquet'}")


if __name__ == "__main__":
    main()
