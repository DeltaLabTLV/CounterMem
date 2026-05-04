#!/usr/bin/env python3
"""
Mock gold/distractor systems — construct-validity figure.

For each of 6 datasets, mean metric value as a function of gold count g.
Used in Section 5 of the CounterMem paper.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORTS = Path("reports/neurips/mock_systems/mock_systems.parquet")
OUT = Path("paper/figures/fig_mock_systems.pdf")

df = pd.read_parquet(REPORTS)

datasets = ["hotpotqa", "pubmedqa", "techqa", "covidqa", "emanual", "finqa"]
metrics = [
    ("one_minus_dap", r"$1{-}\mathrm{DAP}$ (CounterMem)", "tab:blue", "o"),
    ("ragchecker_claim_recall", "RAGChecker claim-recall", "tab:green", "s"),
    ("ragas_cp", "RAGAS context-precision", "tab:orange", "^"),
    ("ragas_faith", "RAGAS faithfulness", "tab:red", "v"),
]

fig, axes = plt.subplots(2, 3, figsize=(11.0, 5.5), sharey=False)
axes = axes.flatten()

for i, ds in enumerate(datasets):
    ax = axes[i]
    sub = df[df.dataset == ds]
    g_levels = sorted(sub.g.unique())
    for col, label, color, marker in metrics:
        means = []
        for g in g_levels:
            v = sub[sub.g == g][col].mean()
            means.append(v)
        ax.plot(g_levels, means, marker=marker, color=color, label=label, lw=1.6, ms=5)
    ax.set_title(ds, fontsize=10)
    ax.set_xlabel(r"gold-passage count $g$", fontsize=9)
    if i % 3 == 0:
        ax.set_ylabel("mean metric value", fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks(g_levels)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.tick_params(labelsize=8)

# One legend across the bottom
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, ncol=4, loc="lower center", fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.02))

plt.tight_layout(rect=[0, 0.05, 1, 1])
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT, bbox_inches="tight")
fig.savefig(OUT.with_suffix(".png"), dpi=150, bbox_inches="tight")
print(f"Saved {OUT}")
print(f"Saved {OUT.with_suffix('.png')}")
