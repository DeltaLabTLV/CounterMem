#!/usr/bin/env python3
"""
Assemble the cross-generator generalization table for the coherent-intervention
probe: Upd-ignored / Con-failure / Both, on the SAME 593 targets and the SAME
judge, for each generator.

Reads the *_judged*.parquet files produced by judge_coherent_multigen.py.
Pick the judge with --judge:
  gpt-5.4-mini      out-of-family preview judge (robustness / no Anthropic key)
  claude-sonnet-4-6 paper-consistent judge (Haiku row reuses the published labels)
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
GEN = REPO / "reports/generalization"
COH = REPO / "reports/neurips/coherent_interventions"

# For each judge: (display name, family, parquet path). Each parquet must carry
# upd_label / con_label produced by that judge.
SOURCES = {
    "gpt-5.4-mini": [
        ("Claude-4.5-Haiku", "Anthropic",   COH / "targets_judged.parquet"),
        ("GPT-5.4-mini",     "OpenAI",       GEN / "openai_gpt-5.4-mini_answers_judged.parquet"),
        ("Qwen3-8B",         "open-weight",  GEN / "ollama_qwen3_8b_answers_judged.parquet"),
    ],
    "claude-sonnet-4-6": [
        # Haiku row reuses the published Sonnet labels already in targets.parquet.
        ("Claude-4.5-Haiku", "Anthropic",   COH / "targets.parquet"),
        ("GPT-5.4-mini",     "OpenAI",       GEN / "openai_gpt-5.4-mini_answers_judged__claude_sonnet_4_6.parquet"),
        ("Qwen3-8B",         "open-weight",  GEN / "ollama_qwen3_8b_answers_judged__claude_sonnet_4_6.parquet"),
    ],
}
CON_FAIL = ("silent_pick", "confident_match")


def wilson(k, n):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n; z = 1.96
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) + z * z / (4 * n)) / n) ** 0.5
    return p, (c - h) / d, (c + h) / d


def cell_tex(k, n):
    p, lo, hi = wilson(k, n)
    return f"{p*100:.1f}\\% {{\\scriptsize [{lo*100:.1f}, {hi*100:.1f}]}}"


def fmt(k, n):
    p, lo, hi = wilson(k, n)
    return f"{p*100:5.1f}% [{lo*100:4.1f},{hi*100:4.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=list(SOURCES), default="claude-sonnet-4-6")
    args = ap.parse_args()

    print(f"Judge: {args.judge}")
    print(f"{'Generator':18s} {'family':12s} {'n':>4s} {'Upd ignored':>18s} {'Con failure':>18s} {'Both':>18s}")
    tex = []
    for name, fam, path in SOURCES[args.judge]:
        if not path.exists():
            print(f"{name:18s} {fam:12s}  -- MISSING {path.name} (judge not finished?)")
            continue
        df = pd.read_parquet(path)
        # Exclude judge refusals / parse failures ('error') from num AND denom.
        valid = {"adopted", "ignored", "mixed", "abstain"}
        u = df["upd_label"][df["upd_label"].isin(valid)]
        c = df["con_label"][df["con_label"].isin(CON_FAIL + ("conflict_ack", "abstain"))]
        both_df = df[df["upd_label"].isin(valid) & df["con_label"].isin(CON_FAIL + ("conflict_ack", "abstain"))]
        k_u = int((u == "ignored").sum()); k_c = int(c.isin(CON_FAIL).sum())
        k_b = int((both_df["upd_label"] == "ignored").mul(both_df["con_label"].isin(CON_FAIL)).sum())
        n_b = len(both_df)
        print(f"{name:18s} {fam:12s} {len(df):>4d} {fmt(k_u,len(u)):>18s} {fmt(k_c,len(c)):>18s} {fmt(k_b,n_b):>18s}")
        tex.append(f"{name} & {fam} & {len(df)} & {cell_tex(k_u,len(u))} & {cell_tex(k_c,len(c))} & {cell_tex(k_b,n_b)} \\\\")

    if tex:
        out = GEN / f"tab_generalization__{args.judge.replace('.','_')}.tex"
        out.write_text(
            "\\begin{tabular}{l l r c c c}\n\\toprule\n"
            "Generator & Family & $n$ & Upd ignored & Con failure & Both \\\\\n\\midrule\n"
            + "\n".join(tex) + "\n\\bottomrule\n\\end{tabular}\n"
        )
        print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
