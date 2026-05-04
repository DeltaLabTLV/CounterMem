#!/usr/bin/env python3
"""
Compute a sensitivity check for answer similarity metrics on cached outputs.

This script reads cached interventional outputs (parquet) and recomputes:
  - PLS_sem = semantic_similarity(base_answer, null_answer)
  - CS_sem  = semantic_similarity(base_answer, contradict_answer)

It then writes a LaTeX table to:
  reports/recomputed_20260120/sim_metric_sensitivity_table.tex
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.countermem.metrics import semantic_similarity  # noqa: E402


OUT_PATH = ROOT / "reports" / "recomputed_20260120" / "sim_metric_sensitivity_table.tex"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    parquet_path: Path


def _ok_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "error" not in df.columns:
        return df
    error = df["error"]
    return df[error.isna() | (error == "")]


def _mean_std(values: Iterable[float]) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    return float(arr.mean()), float(arr.std())


def _fmt_pm(mean: float, std: float, digits: int = 3) -> str:
    return f"${mean:.{digits}f} \\\\pm {std:.{digits}f}$"


def main() -> int:
    specs = [
        DatasetSpec(
            name="HotpotQA",
            parquet_path=ROOT
            / "reports"
            / "recomputed_20260120"
            / "ragbench_interventional_hotpotqa_validation_qwen.parquet",
        ),
        DatasetSpec(
            name="TechQA",
            parquet_path=ROOT
            / "reports"
            / "recomputed_20260120"
            / "ragbench_interventional_techqa_validation_qwen.parquet",
        ),
        DatasetSpec(
            name="PubMedQA",
            parquet_path=ROOT
            / "reports"
            / "recomputed_20260120"
            / "ragbench_interventional_pubmedqa_validation_qwen.parquet",
        ),
    ]

    rows = []
    for spec in specs:
        if not spec.parquet_path.exists():
            raise FileNotFoundError(spec.parquet_path)
        df = pd.read_parquet(spec.parquet_path)
        df = _ok_rows(df)

        pls_sem = [semantic_similarity(a, b) for a, b in zip(df["base_answer"], df["null_answer"])]
        cs_sem = [
            semantic_similarity(a, b) for a, b in zip(df["base_answer"], df["contradict_answer"])
        ]

        pls_sem_m, pls_sem_s = _mean_std(pls_sem)
        cs_sem_m, cs_sem_s = _mean_std(cs_sem)

        pls_tok_m, pls_tok_s = _mean_std(df["pls"].astype(float).tolist())
        cs_tok_m, cs_tok_s = _mean_std(df["cs"].astype(float).tolist())

        pls_rho = float(spearmanr(df["pls"].astype(float).to_numpy(), np.asarray(pls_sem)).correlation)
        cs_rho = float(spearmanr(df["cs"].astype(float).to_numpy(), np.asarray(cs_sem)).correlation)

        rows.append(
            {
                "Dataset": spec.name,
                "n": int(len(df)),
                "PLS_tok": _fmt_pm(pls_tok_m, pls_tok_s),
                "PLS_sem": _fmt_pm(pls_sem_m, pls_sem_s),
                "rho_PLS": f"{pls_rho:.3f}",
                "CS_tok": _fmt_pm(cs_tok_m, cs_tok_s),
                "CS_sem": _fmt_pm(cs_sem_m, cs_sem_s),
                "rho_CS": f"{cs_rho:.3f}",
            }
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("\\\\begin{table}[t]")
    lines.append("\\\\centering")
    lines.append("\\\\small")
    lines.append(
        "\\\\caption{Sensitivity of answer-similarity choice for key interventional signals on cached RAGBench outputs "
        "(Qwen3-8B). We recompute $\\\\text{Sim}$ with a semantic cross-encoder (STS) and compare to the token-overlap "
        "F1 used in the main tables. $\\\\rho$ is Spearman correlation over examples.}"
    )
    lines.append("\\\\label{tab:sim-metric-sensitivity}")
    lines.append("\\\\setlength{\\\\tabcolsep}{4pt}")
    lines.append("\\\\begin{tabular}{l r c c r c c r}")
    lines.append("\\\\toprule")
    lines.append(
        "Dataset & $n$ & PLS$_{tok}$ & PLS$_{sem}$ & $\\\\rho$ & CS$_{tok}$ & CS$_{sem}$ & $\\\\rho$ \\\\"
    )
    lines.append("\\\\midrule")
    for r in rows:
        lines.append(
            f"{r['Dataset']} & {r['n']} & {r['PLS_tok']} & {r['PLS_sem']} & {r['rho_PLS']} & "
            f"{r['CS_tok']} & {r['CS_sem']} & {r['rho_CS']} \\\\"
        )
    lines.append("\\\\bottomrule")
    lines.append("\\\\end{tabular}")
    lines.append("\\\\end{table}")

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
