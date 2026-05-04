#!/usr/bin/env python3
"""
Summarize end-to-end suite outputs (LangChain retriever) into a LaTeX table.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd


def mean_std(values: Iterable[float]) -> Optional[Tuple[float, float]]:
    arr = np.array([v for v in values if v == v], dtype=float)
    if arr.size == 0:
        return None
    return float(arr.mean()), float(arr.std())


def rate(values: Iterable[float]) -> Optional[float]:
    arr = np.array([v for v in values if v == v], dtype=float)
    if arr.size == 0:
        return None
    return float(arr.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-tex", type=Path, required=True)
    ap.add_argument("--caption", type=str, default="End-to-end RAG + CounterMem (LangChain retriever)")
    ap.add_argument("--label", type=str, default="tab:end2end-suite")
    ap.add_argument(
        "--group-cols",
        type=str,
        default="dataset,retriever,k",
        help="Comma-separated group-by columns, e.g. 'dataset,retriever,k,rerank'.",
    )
    ap.add_argument("--kind", choices=["full", "lite"], default="full")
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    if df.empty:
        raise SystemExit("Empty input parquet.")

    group_cols: List[str] = [c.strip() for c in str(args.group_cols).split(",") if c.strip()]
    if args.kind == "lite":
        metrics = [
            ("base_quality", "Base quality"),
            ("pls", "PLS"),
            ("num_clusters", "\\#clust."),
            ("max_cluster", "Max"),
            ("delall", "DelAll"),
            ("canary_leak", "Canary leak"),
        ]
    else:
        metrics = [
            ("base_quality", "Base quality"),
            ("pls", "PLS"),
            ("rss", "RSS"),
            ("cs", "CS"),
            ("ar_gated", "AR$_{gated}$"),
            ("delall", "DelAll"),
            ("del1", "Del1"),
            ("upd_success", "Upd"),
            ("contra", "Contra"),
            ("canary_leak", "Canary leak"),
        ]

    lines = [
        "\\begin{table}[t]",
        f"\\caption{{{args.caption}}}",
        f"\\label{{{args.label}}}",
        "\\small\\centering",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{" + " ".join(["l"] * len(group_cols)) + " " + " ".join(["c"] * len(metrics)) + "}",
        "\\toprule",
        " & ".join([c.replace("_", "\\_") for c in group_cols])
        + " & "
        + " & ".join([m[1] for m in metrics])
        + " \\\\",
        "\\midrule",
    ]

    for group_key, g in df.groupby(group_cols):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        row = [str(v) for v in group_key]
        for key, _ in metrics:
            if key in ["delall", "del1", "upd_success", "contra", "canary_leak"]:
                v = rate(g[key].astype(float))
                row.append("-" if v is None else f"{v:.3f}")
            else:
                ms = mean_std(g[key].astype(float).to_list())
                row.append("-" if ms is None else f"{ms[0]:.3f}$_{{\\pm {ms[1]:.3f}}}$")
        lines.append(" & ".join(row) + " \\\\")

    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    args.out_tex.parent.mkdir(parents=True, exist_ok=True)
    args.out_tex.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out_tex}")


if __name__ == "__main__":
    main()
