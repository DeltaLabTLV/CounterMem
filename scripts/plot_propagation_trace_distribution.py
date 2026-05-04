#!/usr/bin/env python3
"""Stacked horizontal bar chart of per-baseline trace bottleneck distribution.

Reads reports/propagation/analysis_summary.json and writes a vector PDF
(plus a PNG preview) with 3 horizontal bars (A/B/C), each of length 100,
segmented by trace bottleneck class.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CLASS_ORDER = ["retrieval", "rerank", "generator", "none"]
CLASS_LABEL = {
    "retrieval": "blocked by retriever",
    "rerank": "blocked by reranker",
    "generator": "ignored by generator",
    "none": "reached the answer",
}
# Colorblind-safe palette (Wong, 2011)
CLASS_COLOR = {
    "retrieval": "#D55E00",   # vermillion
    "rerank": "#0072B2",      # blue
    "generator": "#009E73",   # green
    "none": "#999999",        # neutral grey
}
ROW_LABEL = {
    "A": "Broken retriever (A)",
    "B": "Broken reranker (B)",
    "C": "Broken generator (C)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path,
                    default=Path("reports/propagation/analysis_summary.json"))
    ap.add_argument("--out", type=Path,
                    default=Path("paper/figures/fig_trace_distribution"))
    args = ap.parse_args()

    summary = json.loads(args.summary.read_text())
    td = summary["trace_distribution"]

    # Map each baseline row to the stage that is engineered to be broken.
    # The y-axis label is colored to match the stage's color in the bar so the
    # reader sees: "the row labelled with this color is the row where THAT
    # stage was broken". The dominant segment in each row should be the same
    # color as the row's label.
    ROW_STAGE = {"A": "retrieval", "B": "rerank", "C": "generator"}

    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    rows = ["A", "B", "C"]
    y_positions = list(range(len(rows)))[::-1]  # A on top

    for y, row_key in zip(y_positions, rows):
        d = td[row_key]
        left = 0
        for cls in CLASS_ORDER:
            n = d[cls]
            if n <= 0:
                continue
            ax.barh(y, n, left=left, height=0.65,
                    color=CLASS_COLOR[cls], edgecolor="white", linewidth=0.8)
            if n >= 6:
                ax.text(left + n / 2, y, str(n),
                        ha="center", va="center",
                        fontsize=10, color="white", weight="bold")
            left += n

    ax.set_yticks(y_positions)
    ax.set_yticklabels([ROW_LABEL[r] for r in rows], fontsize=10)
    # Color each y-tick label to match the broken-stage color in that row.
    for tick, row_key in zip(ax.get_yticklabels(), rows):
        tick.set_color(CLASS_COLOR[ROW_STAGE[row_key]])
        tick.set_fontweight("bold")

    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("counterfactual probes (n=100 per row)", fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", which="both", length=0)
    ax.tick_params(axis="x", which="both", labelsize=9)

    # Title and explainer above the bars.
    ax.set_title(
        "Each row engineers one broken pipeline stage; "
        "segments show where the injected contradiction was lost.\n"
        "Row label color matches the broken stage.",
        fontsize=10, loc="left", pad=10,
    )

    # Legend below the bars.
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLOR[c]) for c in CLASS_ORDER]
    labels = [CLASS_LABEL[c] for c in CLASS_ORDER]
    ax.legend(handles, labels,
              loc="upper center", bbox_to_anchor=(0.5, -0.30),
              ncol=2, frameon=False, fontsize=9, columnspacing=1.2,
              handlelength=1.2, handleheight=1.0)

    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = args.out.with_suffix(".pdf")
    png_path = args.out.with_suffix(".png")
    plt.savefig(pdf_path, bbox_inches="tight")
    plt.savefig(png_path, bbox_inches="tight", dpi=180)
    print(f"Wrote {pdf_path} and {png_path}")


if __name__ == "__main__":
    main()
