#!/usr/bin/env python3
"""
Prepare ExpertQA data for evaluation: flatten question-response-claims into a parquet friendly format.

Each row in the output corresponds to (question, model, answer_string, claims, support labels).
"""

import argparse
import json
from pathlib import Path
from typing import List

import pandas as pd


def load_expertqa_jsonl(path: Path) -> pd.DataFrame:
    rows: List[dict] = []
    with path.open("r", encoding="utf8") as f:
        for entry in map(json.loads, f):
            question = entry["question"]
            meta = entry.get("metadata", {})
            for model_name, ans in entry.get("answers", {}).items():
                claim_support = [c.get("support") for c in ans.get("claims", [])]
                evidences = [c.get("evidence", []) for c in ans.get("claims", [])]
                rows.append(
                    {
                        "question": question,
                        "model": model_name,
                        "answer_string": ans.get("answer_string", ""),
                        "revised_answer_string": ans.get("revised_answer_string"),
                        "claims": ans.get("claims", []),
                        "claim_support": claim_support,
                        "claim_evidence": evidences,
                        "metadata": meta,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/ExpertQA/data/r2_compiled_anon.jsonl"),
        help="Path to ExpertQA r2_compiled_anon.jsonl",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/ExpertQA/expertqa_flat.parquet"),
        help="Output parquet file",
    )
    args = parser.parse_args()

    df = load_expertqa_jsonl(args.input)
    # Serialize nested fields to JSON strings to avoid parquet type errors.
    for col in ["claims", "claim_support", "claim_evidence", "metadata"]:
        df[col] = df[col].apply(json.dumps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
