#!/usr/bin/env python3
"""Plot DBSCAN eps-sweep curve with CounterMem HAC overlay."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "reports" / "neurips"


def main():
    df = pd.read_csv(OUT_DIR / "exp4_dbscan_eps_sweep.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, ds in zip(axes, ["techqa", "pubmedqa"]):
        sub = df[df["dataset"] == ds]
        dbscan = sub[sub["method"] == "DBSCAN"].sort_values("max_cluster")
        countermem = sub[sub["method"] == "CounterMem HAC"]
        ax.plot(dbscan["max_cluster"], dbscan["answer_change"], "o-", color="tab:blue", label="DBSCAN (eps sweep)")
        for _, r in dbscan.iterrows():
            ax.annotate(f"$\\epsilon={r['eps']:.2f}$", (r["max_cluster"], r["answer_change"]),
                        xytext=(5, -10), textcoords="offset points", fontsize=8)
        ax.scatter(countermem["max_cluster"], countermem["answer_change"], marker="*", s=200,
                   color="tab:red", zorder=5, label="CounterMem HAC complete-linkage")
        # Linear trend on DBSCAN points
        x, y = dbscan["max_cluster"].values, dbscan["answer_change"].values
        m, b = np.polyfit(x, y, 1)
        xx = np.linspace(x.min() - 0.3, x.max() + 0.3, 50)
        ax.plot(xx, m * xx + b, "--", color="gray", alpha=0.5, label=f"Linear fit ($\\beta={m:.3f}$)")
        # Compute residual for CounterMem
        countermem_x = countermem["max_cluster"].iloc[0]
        countermem_y = countermem["answer_change"].iloc[0]
        predicted = m * countermem_x + b
        residual = countermem_y - predicted
        ax.set_title(f"{ds} (CounterMem residual = {residual:+.3f})")
        ax.set_xlabel("Mean max-cluster size")
        if ds == "techqa":
            ax.set_ylabel("Mean answer change (redundant subset)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
    fig.suptitle("DBSCAN eps sweep: answer change vs cluster size, CounterMem HAC overlay")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig_dbscan_eps_sweep.pdf")
    fig.savefig(OUT_DIR / "fig_dbscan_eps_sweep.png", dpi=150)
    print(f"Wrote {OUT_DIR/'fig_dbscan_eps_sweep.pdf'} and .png")


if __name__ == "__main__":
    main()
