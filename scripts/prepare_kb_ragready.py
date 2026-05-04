#!/usr/bin/env python3
"""
Convert KB JSONL into a RAG-friendly JSONL with explicit `id`, `content`, and `metadata`.

Input schema (from prepare_kb_sources.py):
  { "id": ..., "dataset": ..., "source": ..., "text": ..., "question": ... }

Output schema per line:
  {
    "id": "<id>",
    "content": "<text>",
    "metadata": {
        "dataset": "...",
        "source": "...",
        "question": "..."
    }
  }

Usage:
  python3 scripts/prepare_kb_ragready.py \
    --input data/kb/all_sources_sample.jsonl \
    --output data/kb/all_sources_sample_ragready.jsonl
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with args.input.open("r", encoding="utf8") as fin, args.output.open(
        "w", encoding="utf8"
    ) as fout:
        for line in fin:
            obj = json.loads(line)
            text = (obj.get("text") or "").strip()
            if not text:
                continue
            out = {
                "id": obj.get("id"),
                "content": text,
                "metadata": {
                    "dataset": obj.get("dataset"),
                    "source": obj.get("source"),
                    "question": obj.get("question"),
                },
            }
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            kept += 1
    print(f"Wrote {kept} records to {args.output}")


if __name__ == "__main__":
    main()
