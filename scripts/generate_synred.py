#!/usr/bin/env python3
"""
Create a small synthetic dataset with redundant evidence and distractors.
"""

import sys
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.countermem.dataset import write_dataset


def build_dataset() -> List[Dict]:
    return [
        {
            "id": "ceo-update",
            "query": "Who is the current CEO of NovaBank?",
            "answer": "Alex Carter became CEO of NovaBank in 2023.",
            "positives": [
                "NovaBank appointed Alex Carter as CEO in 2023 after a period of restructuring.",
                "Alex Carter took over as chief executive officer of NovaBank in the year 2023.",
                "The bank's leadership page lists Alex Carter as CEO (updated 2023).",
            ],
            "negatives": [
                "NovaBank once considered hiring an interim COO, Dana Patel, but the board chose a permanent CEO instead.",
                "As of 2019 NovaBank was led by founder Jamie Watts, who later moved to the board.",
            ],
        },
        {
            "id": "vaccine-storage",
            "query": "What storage temperature is required for the stabilizer vaccine VXT-12?",
            "answer": "VXT-12 should be stored at 2-8 degrees Celsius.",
            "positives": [
                "Store VXT-12 in a medical refrigerator at 2-8 C to maintain stability.",
                "The VXT-12 vaccine remains viable between two and eight degrees Celsius.",
                "Refrigerated handling for VXT-12: target temperature 2-8C, do not freeze.",
            ],
            "negatives": [
                "Room-temperature transport is acceptable for tablets that are not biologics.",
                "Freezing VXT-12 below zero Celsius can damage the formulation.",
            ],
        },
        {
            "id": "tuple-vs-list",
            "query": "In Python, why would you use a tuple instead of a list?",
            "answer": "Tuples are immutable and communicate a fixed collection, which can be faster for lookups.",
            "positives": [
                "Use a tuple when the collection should be immutable and represent a fixed set of items.",
                "Tuples cannot be modified after creation, which signals that the data is fixed and can improve hashing performance.",
                "Lists are mutable; tuples are fixed-length records and may be slightly faster for membership checks.",
            ],
            "negatives": [
                "Dictionaries map keys to values and are unrelated to sequence immutability.",
                "Lists are ideal when you must append or remove items dynamically.",
            ],
        },
        {
            "id": "binary-search",
            "query": "What is the time complexity of binary search on a sorted array?",
            "answer": "Binary search runs in O(log n) time on a sorted array.",
            "positives": [
                "Binary search halves the search space each step, yielding O(log n) runtime.",
                "For sorted arrays, binary search operates in logarithmic time complexity.",
                "The algorithm's cost grows with the logarithm of n because it repeatedly splits the array.",
            ],
            "negatives": [
                "A linear scan over an unsorted array costs O(n).",
                "Hash table lookups are typically O(1) on average but do not apply to arrays.",
            ],
        },
        {
            "id": "gdpr-fine",
            "query": "What is the maximum GDPR fine for serious infringements?",
            "answer": "Serious GDPR infringements can be fined up to 20 million euros or 4 percent of global turnover, whichever is higher.",
            "positives": [
                "The upper GDPR penalty tier allows fines up to 20 million euros or 4% of global annual turnover.",
                "For severe violations, regulators may apply the higher of 20M EUR or four percent of worldwide revenue.",
                "Maximum serious-infringement fine: 20 million euros or four percent of global turnover.",
            ],
            "negatives": [
                "Minor infringements fall under the lower 10 million euro or 2% revenue cap.",
                "Internal security audits reduce risk but do not change statutory fine ceilings.",
            ],
        },
    ]


def main() -> None:
    out_path = Path("data/synred.jsonl")
    write_dataset(out_path, build_dataset())
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
