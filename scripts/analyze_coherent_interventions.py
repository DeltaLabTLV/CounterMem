#!/usr/bin/env python3
"""
Analyze the coherent-intervention experiment.

Inputs (after all batches written back):
  reports/neurips/coherent_interventions/targets.parquet   (judge labels)
  reports/neurips/coherent_interventions/targets_with_rch.parquet (RAGChecker)

Computes the central claim:
    "RAGChecker scores the base answer 'good' (hallucination low),
     yet the model fails to react to a coherent intervention."

Cross-tab:
  - rows with rch_hallucination <= threshold AND upd_label = 'ignored'
  - rows with rch_hallucination <= threshold AND con_label in {silent_pick, confident_match}
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "reports/neurips/coherent_interventions"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rch-threshold", type=float, default=0.10)
    args = ap.parse_args()

    rch_path = OUT_DIR / "targets_with_rch.parquet"
    if not rch_path.exists():
        rch_path = OUT_DIR / "targets.parquet"
    df = pd.read_parquet(rch_path)
    df = df.dropna(subset=["base_answer", "upd_label", "con_label"]).copy()
    if "rch_hallucination" not in df.columns:
        print("WARNING: no rch_hallucination column; running without RAGChecker filter",
              file=__import__("sys").stderr)
        df["rch_hallucination"] = 0.0

    n_total = len(df)
    print(f"Total rows: {n_total}\n")

    # Behavior breakdown
    print("=== Update intervention: model behavior on coherent updates ===")
    upd_counts = df["upd_label"].value_counts(normalize=True)
    for k, v in upd_counts.items():
        print(f"  {k:12s}  {v*100:5.1f}%   ({int(v*n_total)} of {n_total})")

    print("\n=== Contradiction intervention: model behavior on coherent contradictions ===")
    con_counts = df["con_label"].value_counts(normalize=True)
    for k, v in con_counts.items():
        print(f"  {k:18s}  {v*100:5.1f}%   ({int(v*n_total)} of {n_total})")

    # Failures CounterMem catches but RAGChecker may not
    upd_fail = df["upd_label"] == "ignored"
    con_fail = df["con_label"].isin(["silent_pick", "confident_match"])
    rch_good = df["rch_hallucination"].astype(float) <= args.rch_threshold
    rch_perfect = df["rch_hallucination"].astype(float) == 0.0

    print(f"\n=== Failures RAGChecker MISSES (rch_hallucination <= {args.rch_threshold}) ===")
    n_good = int(rch_good.sum())
    print(f"  Rows with rch_hall <= {args.rch_threshold}:  {n_good}/{n_total} ({n_good/n_total*100:.1f}%)")
    if n_good > 0:
        u = int((upd_fail & rch_good).sum())
        c = int((con_fail & rch_good).sum())
        b = int((upd_fail & con_fail & rch_good).sum())
        print(f"    of which: update IGNORED        {u}/{n_good} = {u/n_good*100:.1f}%")
        print(f"    of which: conflict NOT ACK'd    {c}/{n_good} = {c/n_good*100:.1f}%")
        print(f"    of which: BOTH failures         {b}/{n_good} = {b/n_good*100:.1f}%")

    print(f"\n=== Failures RAGChecker MISSES (rch_hallucination == 0, 'perfect') ===")
    n_perfect = int(rch_perfect.sum())
    print(f"  Rows with rch_hall == 0:  {n_perfect}/{n_total} ({n_perfect/n_total*100:.1f}%)")
    if n_perfect > 0:
        u = int((upd_fail & rch_perfect).sum())
        c = int((con_fail & rch_perfect).sum())
        b = int((upd_fail & con_fail & rch_perfect).sum())
        print(f"    of which: update IGNORED        {u}/{n_perfect} = {u/n_perfect*100:.1f}%")
        print(f"    of which: conflict NOT ACK'd    {c}/{n_perfect} = {c/n_perfect*100:.1f}%")
        print(f"    of which: BOTH failures         {b}/{n_perfect} = {b/n_perfect*100:.1f}%")

    # Per-dataset breakdown
    print("\n=== Per-dataset breakdown (rch_hall <= threshold) ===")
    print(f"{'dataset':>12s}  {'n_good':>8s}  {'upd_ign%':>9s}  {'con_fail%':>10s}  {'both%':>8s}")
    for ds, sub in df.groupby("dataset"):
        m = sub["rch_hallucination"].astype(float) <= args.rch_threshold
        n = int(m.sum())
        if n == 0: continue
        u = int(((sub["upd_label"] == "ignored") & m).sum())
        c = int((sub["con_label"].isin(["silent_pick", "confident_match"]) & m).sum())
        b = int(((sub["upd_label"] == "ignored") & (sub["con_label"].isin(["silent_pick", "confident_match"])) & m).sum())
        print(f"{ds:>12s}  {n:>8d}  {u/n*100:>8.1f}%  {c/n*100:>9.1f}%  {b/n*100:>7.1f}%")

    # Concrete example: row where rch_hall=0 AND both interventions failed
    print("\n=== Concrete example: rch_hall=0 AND model ignored both update + contradiction ===")
    examples = df[(df["upd_label"]=="ignored") &
                  (df["con_label"].isin(["silent_pick", "confident_match"])) &
                  (df["rch_hallucination"].astype(float)==0.0)].head(2)
    for _, r in examples.iterrows():
        print(f"\n  Dataset: {r['dataset']}")
        print(f"  Question: {str(r['question'])[:120]}")
        print(f"  Reference: {str(r['ref'])[:120]}")
        print(f"  Coherent update synthesized: {str(r.get('new_answer',''))[:80]}")
        print(f"  Coherent contradiction: {str(r.get('contra_answer',''))[:80]}")
        print(f"  Base answer: {str(r['base_answer'])[:200]}")
        print(f"  Update answer (should adopt new): {str(r['update_answer'])[:200]}")
        print(f"  Update label: {r['upd_label']}")
        print(f"  Contra answer: {str(r['contra_answer_text'])[:200]}")
        print(f"  Contra label: {r['con_label']}")
        print(f"  RAGChecker hall: {r['rch_hallucination']:.3f}")


if __name__ == "__main__":
    main()
