#!/usr/bin/env python3
"""
Build pairwise annotation sample: per-query full ranking of 3 configs.

For each of N sampled queries, the annotator sees ALL 3 (config, retrieved
context, answer) triples side-by-side and produces a strict ranking 1/2/3
(or "all three roughly equal").

This is statistically equivalent to 3 pairwise comparisons per query but
with one cognitive task instead of three.

Output: pairwise_sample.json with N tasks. Each task includes the configs
in randomized column order (per-task) so left-bias is averaged out.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--input", type=Path,
        default=Path("reports/neurips/human_eval_prep_full.parquet"),
    )
    ap.add_argument(
        "--out", type=Path,
        default=Path("reports/neurips/pairwise_sample.json"),
    )
    ap.add_argument(
        "--key", type=Path,
        default=Path("reports/neurips/pairwise_key.json"),
    )
    ap.add_argument("--n-queries", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    df = df[df.get("stage_error", pd.Series([None] * len(df))).isna()].copy()

    configs = sorted(df["config"].unique())
    if len(configs) != 3:
        print(f"Warning: expected 3 configs, found {len(configs)}: {configs}",
              file=sys.stderr)

    rng = random.Random(int(args.seed))

    # Keep only queries where ALL configs produced a non-empty answer
    valid_mask = df["base_answer"].astype(str).str.strip() != ""
    full_q = (
        df[valid_mask].groupby("row_idx")["config"].nunique()
    )
    valid_q = full_q[full_q == len(configs)].index.tolist()
    print(f"Queries with all configs answered: {len(valid_q)}", file=sys.stderr)

    sampled = rng.sample(valid_q, k=min(int(args.n_queries), len(valid_q)))
    print(f"Sampled {len(sampled)} queries", file=sys.stderr)

    # Anonymize configs (stable across all tasks)
    cfg_letters = list("ABCDEFGH")[:len(configs)]
    rng.shuffle(cfg_letters)
    cfg_to_letter = dict(zip(configs, cfg_letters))
    letter_to_cfg = {v: k for k, v in cfg_to_letter.items()}

    tasks = []
    for q_idx in sampled:
        sub = df[df["row_idx"] == q_idx]
        question = str(sub.iloc[0]["question"])
        # Build 3 cards
        cards = []
        for _, row in sub.iterrows():
            cfg = row["config"]
            cards.append({
                "config_letter": cfg_to_letter[cfg],
                "config_real": cfg,
                "retrieved_texts": list(row["retrieved_texts"]),
                "answer": str(row["base_answer"]),
            })
        # Randomize column order per task to avoid left-bias
        rng.shuffle(cards)
        tasks.append({
            "task_id": len(tasks),
            "row_idx": int(q_idx),
            "question": question,
            "cards": cards,
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tasks, indent=2, ensure_ascii=False))
    print(f"Wrote {len(tasks)} tasks -> {args.out}", file=sys.stderr)

    key = {"cfg_to_letter": cfg_to_letter, "letter_to_cfg": letter_to_cfg,
           "n_queries": len(sampled), "n_configs": len(configs),
           "seed": int(args.seed)}
    args.key.write_text(json.dumps(key, indent=2))
    print(f"Wrote key -> {args.key}", file=sys.stderr)
    print(f"\nConfig assignment: {cfg_to_letter}")


if __name__ == "__main__":
    main()
