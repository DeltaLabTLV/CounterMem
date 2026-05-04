#!/usr/bin/env python3
"""
Aggregate all available knowledge sources (ExpertQA evidences + ragbench documents)
into a single JSONL ready for chunking/indexing.

Output schema per line:
{
  "id": "<unique>",
  "dataset": "expertqa" | "ragbench",
  "source": "<details e.g., model/config/split>",
  "text": "<raw evidence/document text>"
}

Usage:
  python3 scripts/prepare_kb_sources.py \
    --expertqa data/ExpertQA/data/r2_compiled_anon.jsonl \
    --ragbench data/ragbench/ragbench_all.parquet \
    --out data/kb/all_sources.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable, Set

import pandas as pd


def normalize_text(text: str) -> str:
    return " ".join(text.split())


def add_unique(entries: Iterable[dict], seen: Set[str], fh) -> int:
    count = 0
    for entry in entries:
        txt = entry.get("text", "")
        if not txt:
            continue
        key = hashlib.sha1(normalize_text(txt).encode("utf8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        count += 1
    return count


def load_expertqa(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf8") as f:
        for row_idx, line in enumerate(f):
            obj = json.loads(line)
            question = obj.get("question", "")
            for model, ans in obj.get("answers", {}).items():
                claims = ans.get("claims", [])
                for ci, claim in enumerate(claims):
                    for ei, ev in enumerate(claim.get("evidence", [])):
                        if not isinstance(ev, str) or not ev.strip():
                            continue
                        yield {
                            "id": f"expertqa-{row_idx}-{model}-c{ci}-e{ei}",
                            "dataset": "expertqa",
                            "source": f"{model}",
                            "text": ev,
                            "question": question,
                        }


def load_ragbench(paths: list[Path]) -> Iterable[dict]:
    for path in paths:
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        for idx, row in df.iterrows():
            cfg = row.get("config", path.stem.split("_")[0])
            split = row.get("split", path.stem.split("_")[-1])
            docs = row.get("documents", [])
            if hasattr(docs, "tolist"):
                docs = docs.tolist()
            if not isinstance(docs, list):
                continue
            for di, doc in enumerate(docs):
                if not isinstance(doc, str) or not doc.strip():
                    continue
                yield {
                    "id": f"ragbench-{cfg}-{split}-{idx}-d{di}",
                    "dataset": "ragbench",
                    "source": f"{cfg}/{split}",
                    "text": doc,
                    "question": row.get("question", ""),
                }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expertqa", type=Path, default=Path("data/ExpertQA/data/r2_compiled_anon.jsonl"))
    parser.add_argument("--ragbench", type=Path, default=Path("data/ragbench"))
    parser.add_argument("--out", type=Path, default=Path("data/kb/all_sources.jsonl"))
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    total = 0

    with args.out.open("w", encoding="utf8") as fh:
        if args.expertqa.exists():
            added = add_unique(load_expertqa(args.expertqa), seen, fh)
            total += added
            print(f"ExpertQA: added {added} unique evidences")
        else:
            print("ExpertQA source missing, skipping")

        rag_paths = []
        if args.ragbench.exists():
            if args.ragbench.is_file():
                rag_paths = [args.ragbench]
            else:
                rag_paths = sorted(args.ragbench.glob("*.parquet"))
        if rag_paths:
            added = add_unique(load_ragbench(rag_paths), seen, fh)
            total += added
            print(f"Ragbench: added {added} documents")
        else:
            print("Ragbench source missing, skipping")

    print(f"Total entries written: {total} -> {args.out}")


if __name__ == "__main__":
    main()
