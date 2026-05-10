#!/usr/bin/env python3
"""
analyze_expertqa_cnsmax.py - re-fit the Table 9 multi-metric ensemble using the
new ExpertQA parquet with proper cluster-knockout CNS_max instead of the
broken Path-A avg_rss.

Mirrors scripts/exp2_multi_metric_value.py but reads the new parquet
(reports/expertqa_cnsmax_haiku45.parquet) and uses cns_max directly as the
cluster-knockout feature.

Outputs:
  reports/neurips/exp2_multimetric_cnsmax_<judge>.csv
  reports/neurips/exp2_multimetric_cnsmax_<judge>_deltas.csv

Compared to the original analysis, the only methodological change is:
  cns_score := countermem["cns_max"]    (new, proper cluster-knockout)
  was        := 1.0 - countermem["avg_rss"]  (old, double-mean LOO-within-cluster)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parent.parent
NEW_PARQUET = REPO / "reports" / "expertqa_cnsmax_haiku45.parquet"
RAGAS_GPT = REPO / "reports" / "ragas_expertqa_200.parquet"
RAGAS_CLAUDE = REPO / "reports" / "neurips" / "ragas_expertqa_200_claude_sonnet.parquet"
OUT_DIR = REPO / "reports" / "neurips"
OUT_DIR.mkdir(parents=True, exist_ok=True)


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
        if ya.sum() in (0, n):
            continue
        deltas.append(fn(ya, oof_b[idx]) - fn(ya, oof_a[idx]))
    deltas = np.asarray(deltas)
    return float(deltas.mean()), float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975)), float((deltas <= 0).mean())


def main() -> None:
    if not NEW_PARQUET.exists():
        raise SystemExit(f"Missing input: {NEW_PARQUET}. Run expertqa_cluster_knockout.py first.")
    cm = pd.read_parquet(NEW_PARQUET)
    ragas_gpt = pd.read_parquet(RAGAS_GPT)
    ragas_claude = pd.read_parquet(RAGAS_CLAUDE)

    cm["one_minus_dap"] = 1.0 - cm["dap"]
    cm["cns_score"] = cm["cns_max"].astype(float)             # NEW: proper cluster-knockout headline
    cm["one_minus_nr"] = 1.0 - cm["nr"]

    print(f"Loaded {len(cm)} rows from {NEW_PARQUET.name}")
    print(f"  cns_max:      mean={cm['cns_max'].mean():.3f}  median={cm['cns_max'].median():.3f}  n_nonnan={cm['cns_max'].notna().sum()}")
    print(f"  cns_mean_legacy: mean={cm['cns_mean_legacy'].mean():.3f}  (old-style LOO mean for sanity)")
    print(f"  dap:          mean={cm['dap'].mean():.3f}  median={cm['dap'].median():.3f}")
    print(f"  nr:           mean={cm['nr'].mean():.3f}  median={cm['nr'].median():.3f}")

    keep_cols = [
        "question", "model", "support_ratio",
        "base_quality", "dap", "cns_max", "cns_mean_legacy", "nr",
        "one_minus_dap", "cns_score", "one_minus_nr",
    ]

    for judge_name, ragas_df in [("gpt4omini", ragas_gpt), ("claude_sonnet", ragas_claude)]:
        merged = pd.merge(
            cm[keep_cols],
            ragas_df[["question", "model", "ragas_faithfulness", "ragas_context_precision"]],
            on=["question", "model"],
            how="inner",
        ).dropna(subset=["ragas_faithfulness", "ragas_context_precision"]).reset_index(drop=True)

        if merged.empty:
            print(f"\n[skip {judge_name}] no rows after merge — check question/model alignment")
            continue

        y = (merged["support_ratio"] >= 0.5).astype(int).to_numpy()
        n = len(y)

        feature_sets = {
            "RAGAS combined": ["ragas_faithfulness", "ragas_context_precision"],
            "1-DAP": ["one_minus_dap"],
            "CounterMem full (1-DAP + CNS_max + NR)": ["one_minus_dap", "cns_score", "nr"],
            "RAGAS + 1-DAP": ["ragas_faithfulness", "ragas_context_precision", "one_minus_dap"],
            "RAGAS + CounterMem full": [
                "ragas_faithfulness", "ragas_context_precision",
                "one_minus_dap", "cns_score", "nr",
            ],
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
        df_pe.to_csv(OUT_DIR / f"exp2_multimetric_cnsmax_{judge_name}.csv", index=False)
        print(f"\n=== Multi-metric ensemble [CNS_max] (judge: {judge_name}, n={n}) ===")
        print(df_pe.to_string(index=False))

        pairs = [
            ("1-DAP", "CounterMem full (1-DAP + CNS_max + NR)"),
            ("RAGAS combined", "RAGAS + CounterMem full"),
            ("RAGAS + 1-DAP", "RAGAS + CounterMem full"),
        ]
        deltas = []
        for a, b in pairs:
            for metric in ("roc", "pr"):
                d, lo, hi, p = boot_delta(oof_preds[a], oof_preds[b], y, metric=metric)
                deltas.append({
                    "a": a, "b": b, "metric": metric.upper() + "-AUC",
                    "delta": d, "ci_lo": lo, "ci_hi": hi, "p_one_sided": p,
                })
        df_d = pd.DataFrame(deltas)
        df_d.to_csv(OUT_DIR / f"exp2_multimetric_cnsmax_{judge_name}_deltas.csv", index=False)
        print(f"\n  Bootstrap deltas:")
        for _, r in df_d.iterrows():
            sig = "*" if r["p_one_sided"] < 0.05 else ""
            print(f"    {r['b']} vs {r['a']} ({r['metric']}){sig}: {r['delta']:+.3f} [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}], p={r['p_one_sided']:.3f}")


if __name__ == "__main__":
    main()
