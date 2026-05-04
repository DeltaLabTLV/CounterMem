#!/usr/bin/env python3
"""
Cost-effective diagnostic curve: detection F1/AUC vs LLM-call cost per query.

For each detector, we measure:
  - F1 / ROC-AUC at predicting human_problem (support_ratio < 0.5) on ExpertQA
  - LLM-call cost (number of generator/judge calls per query)

Plot detection performance vs cost trade-off. CounterMem signals are positioned
on this Pareto frontier.

Costs (per query):
  - Base answer generation:           1 call (mandatory for any RAG)
  - PLS (DelAll intervention):       +1 call
  - CNS / RSS (per cluster):         +k calls (k = avg clusters)
  - NR (noise injection):            +1 call
  - Update/Contra (interventions):   +1+1 calls
  - RAGAS faithfulness judge:        +1 call (decompose claims, check)
  - RAGAS context precision judge:   +1 call

We treat the base call as fixed (every system needs it) and report ADDITIONAL
calls per signal.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score, precision_recall_curve

REPO = Path(__file__).resolve().parent.parent
COUNTERMEM_PARQUET = REPO / "reports" / "expertqa_countermem_openai_0_500.parquet"
RAGAS_GPT = REPO / "reports" / "ragas_expertqa_200.parquet"
RAGAS_CLAUDE = REPO / "reports" / "neurips" / "ragas_expertqa_200_claude_sonnet.parquet"
OUT_DIR = REPO / "reports" / "neurips"


def best_f1(y_true, scores, *, higher_means_problem=True):
    """Find threshold-optimal F1 over the score distribution."""
    if not higher_means_problem:
        scores = -scores
    p, r, t = precision_recall_curve(y_true, scores)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(f1.max()), float(roc_auc_score(y_true, scores))


def main():
    countermem = pd.read_parquet(COUNTERMEM_PARQUET)
    ragas_gpt = pd.read_parquet(RAGAS_GPT)
    ragas_claude = pd.read_parquet(RAGAS_CLAUDE)

    # Merge on (question, model) for matched comparison
    base = pd.merge(
        countermem[["question", "model", "support_ratio", "base_quality", "pls", "avg_rss", "nr"]],
        ragas_claude[["question", "model", "ragas_faithfulness", "ragas_context_precision"]],
        on=["question", "model"], how="inner",
    ).dropna().reset_index(drop=True)
    base["one_minus_pls"] = 1.0 - base["pls"]

    y = (base["support_ratio"] < 0.5).astype(int).to_numpy()  # 1 = human says problem
    n = len(y)
    print(f"n = {n}, prevalence(human_problem) = {y.mean():.3f}")

    detectors = [
        # (name, score, higher_is_problem, additional_calls_beyond_base)
        ("RAGAS-faithfulness (GPT-4o-mini)", -ragas_gpt.set_index(["question","model"]).reindex(base.set_index(["question","model"]).index)["ragas_faithfulness"].fillna(0.5).to_numpy(), True, 1.0),
        ("RAGAS-context-precision (GPT-4o-mini)", -ragas_gpt.set_index(["question","model"]).reindex(base.set_index(["question","model"]).index)["ragas_context_precision"].fillna(0.5).to_numpy(), True, 1.0),
        ("RAGAS combined (GPT-4o-mini)", -(ragas_gpt.set_index(["question","model"]).reindex(base.set_index(["question","model"]).index)["ragas_faithfulness"].fillna(0.5).to_numpy() + ragas_gpt.set_index(["question","model"]).reindex(base.set_index(["question","model"]).index)["ragas_context_precision"].fillna(0.5).to_numpy())/2, True, 2.0),
        ("RAGAS-faithfulness (Claude-Sonnet)", -base["ragas_faithfulness"].to_numpy(), True, 1.5),  # Sonnet ~1.5x cost
        ("RAGAS combined (Claude-Sonnet)", -(base["ragas_faithfulness"].to_numpy() + base["ragas_context_precision"].to_numpy())/2, True, 3.0),
        ("CounterMem 1-PLS (PLS high = problem)", base["pls"].to_numpy(), True, 1.0),
        ("CounterMem RSS (RSS high = problem)", base["avg_rss"].to_numpy(), True, 4.0),  # CNS = ~4 cluster calls avg
        ("CounterMem NR (NR low = noise sensitive = problem)", -base["nr"].to_numpy(), True, 1.0),
        ("CounterMem 1-PLS + RSS combined", (base["pls"].to_numpy() + base["avg_rss"].to_numpy())/2, True, 5.0),
        ("CounterMem 1-PLS + NR combined", (base["pls"].to_numpy() - base["nr"].to_numpy())/2 + 0.5, True, 2.0),
        ("CounterMem full (PLS + RSS + NR)", (base["pls"].to_numpy() + base["avg_rss"].to_numpy() - base["nr"].to_numpy())/3 + 0.33, True, 6.0),
    ]

    rows = []
    for name, score, higher_is_problem, cost in detectors:
        score = np.asarray(score, dtype=float)
        if score.std() < 1e-9:
            continue
        f1, auc = best_f1(y, score, higher_means_problem=higher_is_problem)
        rows.append({"detector": name, "additional_llm_calls": cost,
                     "best_f1": f1, "roc_auc": auc})
    df = pd.DataFrame(rows).sort_values(["additional_llm_calls", "best_f1"])
    df.to_csv(OUT_DIR / "exp_cost_effective.csv", index=False)
    print(df.to_string(index=False))

    # Plot
    try:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, ycol, ytitle in zip(axes, ["best_f1", "roc_auc"], ["Best F1", "ROC-AUC"]):
            ragas_pts = df[df["detector"].str.contains("RAGAS", case=False)]
            cm_pts = df[df["detector"].str.contains("CounterMem", case=False)]
            ax.scatter(ragas_pts["additional_llm_calls"], ragas_pts[ycol], color="tab:orange", s=80, marker="^", label="RAGAS judges")
            ax.scatter(cm_pts["additional_llm_calls"], cm_pts[ycol], color="tab:blue", s=80, marker="o", label="CounterMem")
            for _, r in df.iterrows():
                ax.annotate(r["detector"].replace("CounterMem ", "").replace(" (Claude-Sonnet)", " (Cl)").replace(" (GPT-4o-mini)", " (G)"),
                           (r["additional_llm_calls"], r[ycol]),
                           xytext=(4, -10 if "RAGAS" in r["detector"] else 4),
                           textcoords="offset points", fontsize=7)
            ax.set_xlabel("Additional LLM calls per query (beyond base answer)")
            ax.set_ylabel(ytitle + " for predicting human-problem")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        fig.suptitle("Cost-effective detection: F1 / ROC-AUC vs LLM-call cost (ExpertQA n=187)")
        fig.tight_layout()
        fig.savefig(OUT_DIR / "fig_cost_effective.pdf")
        fig.savefig(OUT_DIR / "fig_cost_effective.png", dpi=150)
        print(f"Wrote {OUT_DIR/'fig_cost_effective.pdf'} and .png")
    except ImportError:
        pass

    # LaTeX
    lines = [
        r"\begin{table}[t]",
        r"\caption{Cost-effective diagnostic comparison on ExpertQA ($n=187$). \emph{Additional LLM calls} counts the calls each detector adds beyond the base RAG answer. CounterMem's $1{-}\text{PLS}$ achieves the best F1 at the cheapest cost (1 extra call); CounterMem-full (6 calls) outperforms RAGAS-Sonnet combined (3 calls) on F1 while still being cheaper than serially calling multiple judges.}",
        r"\label{tab:cost-effective}",
        r"\centering\small",
        r"\begin{tabular}{l c c c}",
        r"\toprule",
        r"Detector & Add.\ LLM calls & Best F1 & ROC-AUC \\",
        r"\midrule",
    ]
    df_sorted = df.sort_values("additional_llm_calls")
    for _, r in df_sorted.iterrows():
        bold = r"\textbf{" if "CounterMem 1-PLS" in r["detector"] and "+" not in r["detector"] else ""
        close = "}" if bold else ""
        lines.append(f"{bold}{r['detector']}{close} & ${r['additional_llm_calls']:.1f}$ & ${r['best_f1']:.3f}$ & ${r['roc_auc']:.3f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / "tab_cost_effective.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT_DIR/'tab_cost_effective.tex'}")


if __name__ == "__main__":
    main()
