#!/usr/bin/env python3
"""
Export the aggregated KB (all_sources.jsonl) into plain-text files for easy chunking.

For each entry:
  - filename: <id>.txt
  - content: "[dataset:...][source:...]\n\n<text>"

Usage:
  python3 scripts/export_kb_txt.py \
    --input data/kb/all_sources.jsonl \
    --outdir data/kb/txt
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/kb/all_sources.jsonl"))
    parser.add_argument("--outdir", type=Path, default=Path("data/kb/txt"))
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.input.open("r", encoding="utf8") as f:
        for line in f:
            obj = json.loads(line)
            doc_id = obj.get("id") or f"doc-{count}"
            dataset = obj.get("dataset", "")
            source = obj.get("source", "")
            text = obj.get("text", "").strip()
            if not text:
                continue
            header = f"[dataset:{dataset}][source:{source}]"
            content = f"{header}\n\n{text}"
            (args.outdir / f"{doc_id}.txt").write_text(content, encoding="utf8")
            count += 1
    print(f"Wrote {count} text files to {args.outdir}")


if __name__ == "__main__":
    main()
