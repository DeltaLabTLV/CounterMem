#!/usr/bin/env python3
"""
Sensitivity of the matched-faithfulness analysis (Section 5.1) to the pairing
threshold: same-dataset configuration pairs from the RAGBench-27 sweep whose
RAGAS-faithfulness means fall within +/- delta, and the max / median within-pair
gap in update following and conflict acknowledgment (Table: matched-faith
sensitivity). Reads reports/neurips/exp1_sweep/{dataset}_{retriever}_k{k}_n150.parquet.
"""
from __future__ import annotations
import itertools
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SWEEP = ROOT / "reports/neurips/exp1_sweep"
DATASETS = ("hotpotqa", "pubmedqa", "techqa")
OUT = ROOT / "reports/neurips/tab_matched_faith_sensitivity.tex"


def load_aggregates() -> pd.DataFrame:
    rows = []
    for ds in DATASETS:
        for retr in ("bm25", "dense", "hybrid"):
            for k in (2, 4, 8):
                df = pd.read_parquet(SWEEP / f"{ds}_{retr}_k{k}_n150.parquet")
                rows.append({"dataset": ds, "retriever": retr, "k": k,
                             "ragas_faith": df["ragas_faith"].mean(),
                             "contra_flag": df["contra_flag"].mean(),
                             "update_changed": df["update_changed"].mean()})
    return pd.DataFrame(rows)


def main() -> None:
    agg = load_aggregates()
    lines = []
    for thr in (0.005, 0.01, 0.02):
        pairs = []
        for _, g in agg.groupby("dataset"):
            for a, b in itertools.combinations(g.to_dict("records"), 2):
                if abs(a["ragas_faith"] - b["ragas_faith"]) <= thr:
                    pairs.append((abs(a["update_changed"] - b["update_changed"]),
                                  abs(a["contra_flag"] - b["contra_flag"])))
        u = [p[0] for p in pairs]; c = [p[1] for p in pairs]
        print(f"delta={thr}: pairs={len(pairs)} upd max={max(u):.2f} med={np.median(u):.2f} "
              f"contra max={max(c):.2f} med={np.median(c):.2f}")
        lines.append(f"${thr}$ & {len(pairs)} & {max(u):.2f} & {np.median(u):.2f} & {max(c):.2f} & {np.median(c):.2f} \\\\")
    OUT.write_text("\\begin{tabular}{crcccc}\n\\toprule\n$\\delta$ & pairs & max & median & max & median \\\\\n\\midrule\n"
                   + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
