#!/usr/bin/env python3
"""
Download the galileo-ai/ragbench datasets and materialize them as Pandas dataframes.

Usage:
  PYTHONPATH=. python3 scripts/download_ragbench.py --out data/ragbench
"""

import argparse
from pathlib import Path
from typing import Iterable, List

import pandas as pd
from datasets import load_dataset


CONFIGS = [
    "covidqa",
    "cuad",
    "delucionqa",
    "emanual",
    "expertqa",
    "finqa",
    "hagrid",
    "hotpotqa",
    "msmarco",
    "pubmedqa",
    "tatqa",
    "techqa",
]

# Keep only the most useful columns for experimentation.
BASE_COLUMNS = [
    "id",
    "question",
    "documents",
    "response",
    "dataset_name",
    "generation_model_name",
    "annotating_model_name",
    "adherence_score",
    "relevance_score",
    "utilization_score",
    "completeness_score",
]


def load_splits(config: str, splits: Iterable[str]) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    for split in splits:
        ds = load_dataset("galileo-ai/ragbench", config, split=split)
        frame = ds.select_columns(
            [col for col in BASE_COLUMNS if col in ds.column_names]
        ).to_pandas()
        frame.insert(0, "config", config)
        frame.insert(1, "split", split)
        frames.append(frame)
    return frames


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs",
        nargs="+",
        default=CONFIGS,
        help="Which configs to download (default: all).",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "validation", "test"],
        help="Splits to materialize.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/ragbench"),
        help="Output directory for parquet files.",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    merged_frames: List[pd.DataFrame] = []

    for config in args.configs:
        for frame in load_splits(config, args.splits):
            split = frame["split"].iat[0]
            out_file = args.out / f"{config}_{split}.parquet"
            frame.to_parquet(out_file, index=False)
            print(f"Wrote {out_file} ({len(frame)} rows)")
            merged_frames.append(frame)

    # Concatenated view for quick prototyping.
    if merged_frames:
        all_frame = pd.concat(merged_frames, ignore_index=True)
        all_out = args.out / "ragbench_all.parquet"
        all_frame.to_parquet(all_out, index=False)
        print(f"Wrote {all_out} ({len(all_frame)} total rows)")


if __name__ == "__main__":
    main()
