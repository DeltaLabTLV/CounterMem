#!/usr/bin/env python3
"""
Sample a subset of the KB JSONL.

Usage:
  python3 scripts/sample_kb.py \
    --input data/kb/all_sources.jsonl \
    --output data/kb/all_sources_sample.jsonl \
    --fraction 0.1 \
    --seed 42
"""

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    kept = 0
    total = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open("r", encoding="utf8") as fin, args.output.open(
        "w", encoding="utf8"
    ) as fout:
        for line in fin:
            total += 1
            if rng.random() <= args.fraction:
                fout.write(line)
                kept += 1
    print(f"Sampled {kept}/{total} (~{kept/total:.2%}) to {args.output}")


if __name__ == "__main__":
    main()
