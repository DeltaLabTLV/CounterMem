#!/usr/bin/env python3
"""
Build the annotation sample for the user-conducted human evaluation on
ExpertQA configs (NOT the same as scripts/build_annotation_sample.py,
which is the older PLS-stratified sampler for RAGBench).

Inputs the prep parquet (3 configs x 200 queries with retrieved_texts and
generated answers), samples 30 queries (deterministic with seed), produces
30 x 3 = 90 (query, context, answer) triples in randomized order with
ANONYMIZED config IDs (#A, #B, #C). The mapping #ID -> config_name is
saved separately for post-annotation analysis.

Output: a JSON file the Streamlit app reads, plus a key file.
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
        default=Path("reports/neurips/human_eval_sample.json"),
    )
    ap.add_argument(
        "--key", type=Path,
        default=Path("reports/neurips/human_eval_key.json"),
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

    # Keep only queries where ALL configs produced an answer
    valid_q = (
        df[df["base_answer"].astype(str).str.strip() != ""]
        .groupby("row_idx")["config"].nunique()
    )
    valid_q = valid_q[valid_q == len(configs)].index.tolist()
    print(f"Queries with all configs answered: {len(valid_q)}", file=sys.stderr)

    sampled = rng.sample(valid_q, k=min(int(args.n_queries), len(valid_q)))
    print(f"Sampled {len(sampled)} queries", file=sys.stderr)

    # Anonymize configs with stable letters (assignment shuffled by seed)
    cfg_letters = list("ABCDEFGH")[:len(configs)]
    rng.shuffle(cfg_letters)
    cfg_to_letter = dict(zip(configs, cfg_letters))
    letter_to_cfg = {v: k for k, v in cfg_to_letter.items()}

    pairs = []
    for q_idx in sampled:
        sub = df[df["row_idx"] == q_idx]
        for _, row in sub.iterrows():
            cfg = row["config"]
            pairs.append({
                "row_idx": int(q_idx),
                "config_letter": cfg_to_letter[cfg],
                "config_real": cfg,
                "question": str(row["question"]),
                "retrieved_texts": list(row["retrieved_texts"]),
                "answer": str(row["base_answer"]),
            })

    rng.shuffle(pairs)
    for i, p in enumerate(pairs):
        p["pair_id"] = i

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(pairs, indent=2, ensure_ascii=False))
    print(f"Wrote {len(pairs)} pairs -> {args.out}", file=sys.stderr)

    key = {"cfg_to_letter": cfg_to_letter, "letter_to_cfg": letter_to_cfg,
           "n_queries": len(sampled), "n_configs": len(configs),
           "seed": int(args.seed)}
    args.key.write_text(json.dumps(key, indent=2))
    print(f"Wrote key -> {args.key}", file=sys.stderr)
    print(f"\nConfig assignment: {cfg_to_letter}")


if __name__ == "__main__":
    main()
