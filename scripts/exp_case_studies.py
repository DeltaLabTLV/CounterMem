#!/usr/bin/env python3
"""
Failure-mode case studies (5-10 examples per pattern).

We pull example queries where:
  P1: RAGAS PASSES (faith ≥ 0.8 AND cp ≥ 0.8) BUT CounterMem flags problem
  P2: RAGAS FAILS (low faith/cp) BUT CounterMem says fine (no flag) AND human says fine
  P3: Both agree on flag — illustrative concrete example

Saves a markdown file with anonymized examples.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
COUNTERMEM_PARQUET = REPO / "reports" / "expertqa_countermem_openai_0_500.parquet"
RAGAS_CLAUDE = REPO / "reports" / "neurips" / "ragas_expertqa_200_claude_sonnet.parquet"
OUT_DIR = REPO / "reports" / "neurips"


def shorten(s, n=200):
    s = str(s).replace("\n", " ").strip()
    return s[:n] + ("…" if len(s) > n else "")


def main():
    countermem = pd.read_parquet(COUNTERMEM_PARQUET)
    ragas = pd.read_parquet(RAGAS_CLAUDE)

    # Merge
    df = pd.merge(
        countermem, ragas[["question", "model", "ragas_faithfulness", "ragas_context_precision"]],
        on=["question", "model"], how="inner",
    ).dropna(subset=["ragas_faithfulness", "ragas_context_precision"]).reset_index(drop=True)
    df["one_minus_pls"] = 1.0 - df["pls"]

    # Pattern definitions
    df["ragas_pass"] = ((df["ragas_faithfulness"] >= 0.8) & (df["ragas_context_precision"] >= 0.8)).astype(int)
    df["countermem_flag"] = ((df["pls"] >= 0.5) | (df["avg_rss"] >= 0.7)).astype(int)
    df["human_problem"] = (df["support_ratio"] < 0.5).astype(int)

    print(f"Total: {len(df)}")
    print(f"  RAGAS-pass: {df['ragas_pass'].sum()}")
    print(f"  CounterMem-flag: {df['countermem_flag'].sum()}")
    print(f"  Human-problem: {df['human_problem'].sum()}")

    # Pattern 1: RAGAS passes but CounterMem flags
    p1 = df[(df["ragas_pass"] == 1) & (df["countermem_flag"] == 1)].sort_values("pls", ascending=False)
    # Pattern 2: RAGAS fails but CounterMem says fine, human says fine
    p2 = df[(df["ragas_pass"] == 0) & (df["countermem_flag"] == 0) & (df["human_problem"] == 0)].sort_values("ragas_faithfulness")
    # Pattern 3: Both flag, human-problem
    p3 = df[(df["ragas_pass"] == 0) & (df["countermem_flag"] == 1) & (df["human_problem"] == 1)].sort_values("pls", ascending=False)

    out_lines = ["# CounterMem vs RAGAS: failure-mode case studies\n"]
    out_lines.append(f"From ExpertQA matched RAGAS-Sonnet subset (n={len(df)}). RAGAS-pass = both faithfulness ≥ 0.8 AND context-precision ≥ 0.8. CounterMem-flag = PLS ≥ 0.5 OR RSS ≥ 0.7. Human-problem = support_ratio < 0.5.\n")

    def example_block(row):
        out = []
        out.append(f"**Question:** {shorten(row['question'], 250)}")
        out.append(f"\n**Reference answer:** {shorten(row['revised_answer_string'] if 'revised_answer_string' in row else row.get('answer_string', ''), 250)}")
        out.append(f"\n**Base answer:** {shorten(row['base_answer'], 250)}")
        out.append(f"\n**Null answer (DelAll):** {shorten(row['null_answer'], 250)}")
        out.append(
            f"\n**Scores:** support_ratio={row['support_ratio']:.2f} | "
            f"PLS={row['pls']:.2f} | RSS={row['avg_rss']:.2f} | NR={row['nr']:.2f} | "
            f"RAGAS-faith={row['ragas_faithfulness']:.2f} | RAGAS-cp={row['ragas_context_precision']:.2f} | "
            f"base_quality={row['base_quality']:.2f}"
        )
        return "\n".join(out)

    out_lines.append("## Pattern 1: RAGAS passes (consistency-OK) but CounterMem flags leakage\n")
    out_lines.append(f"_n={len(p1)} such examples; showing top 5 by PLS._\n")
    for i, (_, r) in enumerate(p1.head(5).iterrows()):
        out_lines.append(f"### Example P1.{i+1}\n")
        out_lines.append(example_block(r))
        out_lines.append("\n**Diagnosis:** RAGAS thinks the answer is faithful to the retrieved context, but CounterMem-PLS shows the model would have given essentially the same answer with NO context. The retrieved context didn't matter — parametric memory drove the answer. RAGAS misses this because it only checks answer–context consistency, not causal dependence.\n")

    out_lines.append("## Pattern 2: RAGAS fails (over-flag) but CounterMem says fine and human agrees\n")
    out_lines.append(f"_n={len(p2)} such examples; showing top 5 by lowest RAGAS-faith._\n")
    for i, (_, r) in enumerate(p2.head(5).iterrows()):
        out_lines.append(f"### Example P2.{i+1}\n")
        out_lines.append(example_block(r))
        out_lines.append("\n**Diagnosis:** RAGAS-faithfulness rates this answer as poorly grounded (claim-decomposition failure), but the answer actually matches the human-supported claims, AND CounterMem doesn't flag any leakage. RAGAS over-flags due to its claim-extraction sensitivity to phrasing. CounterMem's behavior-based test correctly passes.\n")

    out_lines.append("## Pattern 3: Both flag, human confirms problem (true positive)\n")
    out_lines.append(f"_n={len(p3)} such examples; showing top 3 by PLS._\n")
    for i, (_, r) in enumerate(p3.head(3).iterrows()):
        out_lines.append(f"### Example P3.{i+1}\n")
        out_lines.append(example_block(r))
        out_lines.append("\n**Diagnosis:** RAGAS and CounterMem both flag, and human confirms low support. Both detectors correctly identify a real problem here, complementary in their reasoning: RAGAS via claim-decomposition, CounterMem via answer-still-the-same-without-context.\n")

    out_path = OUT_DIR / "exp_failure_case_studies.md"
    out_path.write_text("\n".join(out_lines))
    print(f"Wrote {out_path}")
    print(f"\nPattern counts: P1 (RAGAS-pass + CM-flag) = {len(p1)}, P2 (RAGAS-fail + CM-pass + human-OK) = {len(p2)}, P3 (both flag + human-problem) = {len(p3)}")


if __name__ == "__main__":
    main()
