from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List
import json


@dataclass
class QAExample:
    """Represents one query with redundant evidence and distractors."""

    example_id: str
    query: str
    answer: str
    positives: List[str]
    negatives: List[str]


def load_dataset(path: Path) -> List[QAExample]:
    """Load a JSONL dataset produced by scripts/generate_synred.py."""
    examples: List[QAExample] = []
    with path.open("r", encoding="utf8") as f:
        for line in f:
            record = json.loads(line)
            examples.append(
                QAExample(
                    example_id=record["id"],
                    query=record["query"],
                    answer=record["answer"],
                    positives=record["positives"],
                    negatives=record["negatives"],
                )
            )
    return examples


def write_dataset(path: Path, rows: Iterable[dict]) -> None:
    """Write rows as JSONL (used by the dataset generator script)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
