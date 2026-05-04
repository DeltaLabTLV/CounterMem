#!/usr/bin/env python3
"""
Export a few concrete UPDATE/CONTRA examples to a small LaTeX table.

Requires a parquet produced by scripts/interventional_ragbench_eval.py AFTER it records:
  - update_new_ref
  - update_note
  - contradiction_doc
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def tex_escape(s: str) -> str:
    s = (s or "").replace("\\", "\\textbackslash{}")
    for a, b in [
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
        ("~", "\\textasciitilde{}"),
        ("^", "\\textasciicircum{}"),
    ]:
        s = s.replace(a, b)
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_parquet(args.data)
    cols = ["question", "response", "update_new_ref", "update_note", "contradiction_doc"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")

    sample = df.sample(n=min(args.n, len(df)), random_state=int(args.seed))

    lines = [
        "\\begin{table}[t]",
        "\\caption{Examples of the UPDATE/CONTRA interventions (template-based).}",
        "\\label{tab:update-contra-examples}",
        "\\small\\centering",
        "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{p{0.23\\textwidth} p{0.20\\textwidth} p{0.20\\textwidth} p{0.30\\textwidth}}",
        "\\toprule",
        "Question & Ref answer & Injected new ref & CONTRA passage (excerpt) \\\\",
        "\\midrule",
    ]
    for _, r in sample.iterrows():
        q = tex_escape(str(r["question"])[:220])
        ref = tex_escape(str(r["response"])[:140])
        new_ref = tex_escape(str(r["update_new_ref"])[:140])
        contra = tex_escape(str(r["contradiction_doc"])[:240])
        lines.append(f"{q} & {ref} & {new_ref} & {contra} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

