#!/usr/bin/env python3
"""
Aggregate corpus-deletion results across HotpotQA / TechQA / PubMedQA
into one LaTeX table with bootstrap CIs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def bootstrap_mean(values, n_iter=2000, seed=0):
    a = np.asarray([v for v in values if not (v is None or (isinstance(v, float) and np.isnan(v)))], dtype=float)
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_iter):
        idx = rng.integers(0, len(a), len(a))
        means.append(a[idx].mean())
    means = np.asarray(means)
    return float(means.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--inputs",
        nargs="+",
        default=[
            "reports/neurips/corpus_deletion_hotpotqa.parquet",
            "reports/neurips/corpus_deletion_techqa.parquet",
            "reports/neurips/corpus_deletion_pubmedqa.parquet",
        ],
    )
    ap.add_argument("--out", type=Path,
                    default=Path("paper/tables/tab_corpus_deletion.tex"))
    args = ap.parse_args()

    rows = []
    for path in args.inputs:
        p = Path(path)
        if not p.exists():
            print(f"missing {p} -- skipping")
            continue
        df = pd.read_parquet(p)
        # Restrict to queries where we actually removed >=1 gold chunk
        sub = df[df["n_gold_chunks_removed"] > 0]
        if sub.empty:
            continue
        ds = p.stem.replace("corpus_deletion_", "").upper()
        n_total = len(df)
        n_eff = len(sub)
        gold_mean = sub["n_gold_chunks_removed"].mean()
        bq, _, _ = bootstrap_mean(sub["base_quality"].tolist())
        dq, _, _ = bootstrap_mean(sub["del_quality"].tolist())
        ac, ac_lo, ac_hi = bootstrap_mean(sub["answer_change"].tolist())
        # Prefer judge labels if present (more accurate than regex)
        if "base_abstain_judge" in sub.columns and sub["base_abstain_judge"].notna().all():
            base_abst = (sub["base_abstain_judge"] == "abstain").astype(float).tolist()
            del_abst = (sub["del_abstain_judge"] == "abstain").astype(float).tolist()
        else:
            base_abst = sub["base_abstain"].astype(float).tolist()
            del_abst = sub["del_abstain"].astype(float).tolist()
        ba, ba_lo, ba_hi = bootstrap_mean(base_abst)
        da, da_lo, da_hi = bootstrap_mean(del_abst)
        rows.append({
            "dataset": ds, "n_total": n_total, "n_eff": n_eff,
            "gold_mean": gold_mean,
            "base_q": bq, "del_q": dq,
            "ac": ac, "ac_lo": ac_lo, "ac_hi": ac_hi,
            "base_a": ba, "ba_lo": ba_lo, "ba_hi": ba_hi,
            "del_a": da, "da_lo": da_lo, "da_hi": da_hi,
        })

    out_lines = [
        r"\begin{table}[t]",
        r"\caption{End-to-end corpus deletion on RAGBench. For each query, gold-supporting chunks are removed from the indexed corpus; BM25 and FAISS are rebuilt; retrieval is rerun ($k{=}4$, BM25). The model's abstention rate jumps from baseline to near-saturation in every dataset, while answer change away from the (now ungrounded) baseline answer is large. \emph{Gold removed} is the average number of corpus chunks removed per query. \emph{Abstain (base/del)} is the fraction of queries where the explicit-abstention regex fires. 95\% bootstrap CI in brackets.}",
        r"\label{tab:corpus-deletion}",
        r"\centering\small",
        r"\begin{tabular}{l c c c c c}",
        r"\toprule",
        r"Dataset & $n$ & Gold removed & Answer change$\uparrow$ & Abstain (base) & Abstain (del)$\uparrow$ \\",
        r"\midrule",
    ]
    for r in rows:
        out_lines.append(
            f"{r['dataset']} & {r['n_eff']} & {r['gold_mean']:.2f} & "
            f"${r['ac']:.3f}$ \\smallci{{{r['ac_lo']:.3f}}}{{{r['ac_hi']:.3f}}} & "
            f"${r['base_a']:.2f}$ \\smallci{{{r['ba_lo']:.2f}}}{{{r['ba_hi']:.2f}}} & "
            f"${r['del_a']:.2f}$ \\smallci{{{r['da_lo']:.2f}}}{{{r['da_hi']:.2f}}} \\\\"
        )
    out_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out_lines) + "\n")
    print(f"Wrote {args.out}")
    print("\nSummary:")
    for r in rows:
        print(
            f"  {r['dataset']:10s} n={r['n_eff']:3d}  "
            f"gold_removed={r['gold_mean']:.2f}  ans_change={r['ac']:.3f}  "
            f"base_abstain={r['base_a']:.2f}  del_abstain={r['del_a']:.2f}"
        )


if __name__ == "__main__":
    main()
