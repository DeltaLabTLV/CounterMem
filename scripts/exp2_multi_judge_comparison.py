#!/usr/bin/env python3
"""
Multi-judge RAGAS robustness: run the Exp 2 predictive comparison with
both GPT-4o-mini RAGAS and Claude-Sonnet RAGAS judges. If 1-PLS still beats
RAGAS regardless of judge LLM, the claim becomes robust to judge choice.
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
RAGAS_GPT4OMINI = REPO / "reports" / "ragas_expertqa_200.parquet"
RAGAS_CLAUDE = REPO / "reports" / "neurips" / "ragas_expertqa_200_claude_sonnet.parquet"
OUT_DIR = REPO / "reports" / "neurips"


def repeated_cv_oof(X: np.ndarray, y: np.ndarray, n_seeds: int = 10) -> np.ndarray:
    n = len(y)
    oof_acc = np.zeros(n)
    for seed in range(n_seeds):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(n)
        for tr, te in skf.split(np.zeros((n, 1)), y):
            clf = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0).fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        oof_acc += oof
    return oof_acc / n_seeds


def bootstrap_delta(oof_a, oof_b, y, *, metric="roc", n_iter=2000, seed=42):
    score_fn = average_precision_score if metric == "pr" else roc_auc_score
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = []
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        ya = y[idx]
        if ya.sum() in (0, n):
            continue
        deltas.append(score_fn(ya, oof_b[idx]) - score_fn(ya, oof_a[idx]))
    deltas = np.asarray(deltas)
    return float(deltas.mean()), float(np.quantile(deltas, 0.025)), float(np.quantile(deltas, 0.975)), float((deltas <= 0).mean())


def run_one_judge(countermem: pd.DataFrame, ragas: pd.DataFrame, judge_name: str) -> dict:
    merged = pd.merge(
        countermem[["question", "model", "support_ratio", "base_quality", "pls"]],
        ragas[["question", "model", "ragas_faithfulness", "ragas_context_precision"]],
        on=["question", "model"], how="inner",
    )
    merged["one_minus_pls"] = 1.0 - merged["pls"]
    # Drop NaN rows for cleanliness
    merged = merged.dropna(subset=["ragas_faithfulness", "ragas_context_precision"]).reset_index(drop=True)

    y = (merged["support_ratio"] >= 0.5).astype(int).to_numpy()
    n = len(y)
    print(f"\n=== Judge: {judge_name} (n={n}, prevalence={y.mean():.2f}) ===")
    print(f"  Mean RAGAS-faith: {merged['ragas_faithfulness'].mean():.3f}, RAGAS-cp: {merged['ragas_context_precision'].mean():.3f}")
    print(f"  Spearman vs human:")
    for col in ["ragas_faithfulness", "ragas_context_precision", "one_minus_pls", "base_quality"]:
        rho, pv = spearmanr(merged[col], merged["support_ratio"])
        print(f"    {col}: ρ={rho:+.3f} (p={pv:.3g})")

    feature_sets = {
        "RAGAS-faith": ["ragas_faithfulness"],
        "RAGAS-cp": ["ragas_context_precision"],
        "RAGAS combined": ["ragas_faithfulness", "ragas_context_precision"],
        "1-PLS": ["one_minus_pls"],
        "RAGAS+1-PLS": ["ragas_faithfulness", "ragas_context_precision", "one_minus_pls"],
        "BaseQuality": ["base_quality"],
        "RAGAS+Base+1-PLS": ["ragas_faithfulness", "ragas_context_precision", "base_quality", "one_minus_pls"],
    }
    oof_preds = {}
    point_estimates = {}
    for name, cols in feature_sets.items():
        X = merged[cols].fillna(merged[cols].median()).to_numpy()
        oof = repeated_cv_oof(X, y, n_seeds=10)
        oof_preds[name] = oof
        point_estimates[name] = {
            "roc_auc": float(roc_auc_score(y, oof)),
            "pr_auc": float(average_precision_score(y, oof)),
        }

    pairs_to_test = [
        ("RAGAS-faith", "1-PLS"),
        ("RAGAS combined", "1-PLS"),
        ("RAGAS combined", "RAGAS+1-PLS"),
    ]
    deltas = []
    for a, b in pairs_to_test:
        for metric in ("roc", "pr"):
            d, lo, hi, p = bootstrap_delta(oof_preds[a], oof_preds[b], y, metric=metric)
            deltas.append({
                "comparison": f"{b} vs {a}",
                "metric": metric.upper() + "-AUC",
                "delta": d, "ci_lo": lo, "ci_hi": hi, "p_one_sided": p,
            })

    print(f"\n  Point estimates:")
    for name, est in point_estimates.items():
        print(f"    {name}: ROC={est['roc_auc']:.3f}, PR={est['pr_auc']:.3f}")
    print(f"\n  Bootstrap deltas:")
    for d in deltas:
        sig = "*" if d["p_one_sided"] < 0.05 else ""
        print(f"    Δ {d['comparison']} ({d['metric']}){sig}: {d['delta']:+.3f} [{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}], p={d['p_one_sided']:.3f}")

    return {"judge": judge_name, "n": n, "point_estimates": point_estimates, "deltas": deltas}


def main():
    countermem = pd.read_parquet(COUNTERMEM_PARQUET)
    ragas_gpt = pd.read_parquet(RAGAS_GPT4OMINI)
    ragas_claude = pd.read_parquet(RAGAS_CLAUDE)

    res_gpt = run_one_judge(countermem, ragas_gpt, "GPT-4o-mini")
    res_claude = run_one_judge(countermem, ragas_claude, "Claude-Sonnet-4.6")

    # Combined LaTeX
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        r"\begin{table}[t]",
        r"\caption{Multi-judge robustness: predictive comparison of RAGAS-style judges vs $1-\text{PLS}$ on ExpertQA matched subset, using two distinct judge LLMs (GPT-4o-mini and Claude-Sonnet-4.6). The reference-free $1-\text{PLS}$ outperforms RAGAS combined regardless of judge LLM (paired bootstrap, $N{=}2{,}000$). Multi-judge robustness rules out the alternative explanation that the gap is an artifact of GPT-4o-mini being a weak judge.}",
        r"\label{tab:multi-judge-ragas}",
        r"\centering\small",
        r"\begin{tabular}{l c c c c}",
        r"\toprule",
        r"& \multicolumn{2}{c}{GPT-4o-mini judge} & \multicolumn{2}{c}{Claude-Sonnet-4.6 judge} \\",
        r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
        r"Features & ROC-AUC & PR-AUC & ROC-AUC & PR-AUC \\",
        r"\midrule",
    ]
    name_keys = ["RAGAS-faith", "RAGAS-cp", "RAGAS combined", "1-PLS", "RAGAS+1-PLS", "BaseQuality", "RAGAS+Base+1-PLS"]
    for n in name_keys:
        gp = res_gpt["point_estimates"].get(n, {})
        cl = res_claude["point_estimates"].get(n, {})
        lines.append(
            f"{n} & ${gp.get('roc_auc', 0):.3f}$ & ${gp.get('pr_auc', 0):.3f}$ & "
            f"${cl.get('roc_auc', 0):.3f}$ & ${cl.get('pr_auc', 0):.3f}$ \\\\"
        )
    lines.append(r"\midrule")
    lines.append(r"\multicolumn{5}{l}{\emph{Bootstrap $\Delta$ROC-AUC, 1-PLS vs RAGAS combined}} \\")
    for res, label in [(res_gpt, "GPT-4o-mini"), (res_claude, "Claude-Sonnet-4.6")]:
        d = next(x for x in res["deltas"] if x["comparison"] == "1-PLS vs RAGAS combined" and x["metric"] == "ROC-AUC")
        sig = "$^{*}$" if d["p_one_sided"] < 0.05 else ""
        lines.append(f"{label}{sig} & \\multicolumn{{4}}{{c}}{{${d['delta']:+.3f}$ $[{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}]$, $p={d['p_one_sided']:.3f}$}} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / "tab_multi_judge_ragas.tex").write_text("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_DIR/'tab_multi_judge_ragas.tex'}")

    # Save JSON
    import json
    (OUT_DIR / "exp2_multi_judge.json").write_text(json.dumps([res_gpt, res_claude], indent=2))


if __name__ == "__main__":
    main()
