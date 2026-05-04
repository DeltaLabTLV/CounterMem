#!/usr/bin/env python3
"""Sanity audit of RAGBench judge scores used in CounterMem Section 5.1.

Three checks:
  (1) Distribution per dataset / metric: min, percentiles, max -- exposes the
      well-known fact that RAGBench's relevance / utilization scores are
      *fractions of the context* and never reach 1.0 (frequently capped well
      below 0.5), so an absolute threshold of 0.5 is meaningless for them.
  (2) Threshold sensitivity: fail-rate at thresholds 0.3, 0.5, 0.7 (the value
      currently quoted in the paper) and at *per-dataset percentile* thresholds
      (median, P75, P90) which are scale-invariant.
  (3) Orientation spot-check: print the lowest-utilization-score and highest-
      utilization-score example per dataset, so a reader can verify by eye that
      higher score really means more utilization (not the inverted convention).

Outputs:
  reports/neurips/audit_ragbench_distribution.csv
  reports/neurips/audit_ragbench_threshold_sweep.csv
  reports/neurips/audit_ragbench_spotcheck.json
  reports/neurips/audit_ragbench_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "reports" / "neurips"

DATASETS = {
    "TechQA": REPO / "reports" / "countermem_techqa_val_304_claude.parquet",
    "HotpotQA": REPO / "reports" / "countermem_hotpotqa_val_424_claude.parquet",
    "PubMedQA": REPO / "reports" / "countermem_pubmedqa_val_500_claude.parquet",
}

METRICS = ["adherence_score", "relevance_score", "utilization_score", "completeness_score"]
ABS_THRESHOLDS = [0.3, 0.5, 0.7]
PERCENTILE_THRESHOLDS = [0.50, 0.25, 0.10]  # fail = below this percentile


def to_float(series: pd.Series) -> pd.Series:
    if series.dtype == bool:
        return series.astype(float)
    return series.astype(float)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # (1) and (2): distribution + threshold sweep
    dist_rows = []
    thresh_rows = []
    spot_rows: dict[str, dict] = {}
    summary: dict[str, dict] = {}

    for name, fp in DATASETS.items():
        if not fp.exists():
            print(f"[skip] {name}: {fp} missing", file=sys.stderr)
            continue
        df = pd.read_parquet(fp)
        ds_summary: dict[str, dict] = {"n": len(df)}
        for col in METRICS:
            if col not in df.columns:
                print(f"[skip] {name}.{col}: missing", file=sys.stderr)
                continue
            s = to_float(df[col])

            stats = {
                "min": float(s.min()),
                "p10": float(s.quantile(0.10)),
                "p25": float(s.quantile(0.25)),
                "median": float(s.median()),
                "p75": float(s.quantile(0.75)),
                "p90": float(s.quantile(0.90)),
                "max": float(s.max()),
                "mean": float(s.mean()),
                "std": float(s.std()),
                "n": int(len(s)),
            }
            dist_rows.append({"dataset": name, "metric": col, **stats})

            for t in ABS_THRESHOLDS:
                thresh_rows.append({
                    "dataset": name,
                    "metric": col,
                    "kind": "absolute",
                    "threshold": t,
                    "fail_rate_below": float((s < t).mean()),
                })
            for p in PERCENTILE_THRESHOLDS:
                thr = float(s.quantile(p))
                thresh_rows.append({
                    "dataset": name,
                    "metric": col,
                    "kind": f"percentile_p{int(p * 100)}",
                    "threshold": thr,
                    "fail_rate_below": float((s < thr).mean()),
                })

            ds_summary[col] = stats

        summary[name] = ds_summary

        # (3) Orientation spot-check: low and high utilization examples
        if "utilization_score" in df.columns:
            s = to_float(df["utilization_score"])
            order = s.argsort()
            low_idx = int(order.iloc[0])
            high_idx = int(order.iloc[-1])

            def _example(idx: int) -> dict:
                row = df.iloc[idx]
                docs = row.get("documents")
                if isinstance(docs, (list, tuple, np.ndarray)):
                    docs_text = " || ".join(str(d) for d in list(docs)[:2])[:600]
                else:
                    docs_text = str(docs)[:600]
                return {
                    "row_idx": idx,
                    "utilization_score": float(s.iloc[idx]),
                    "adherence_score": float(to_float(df["adherence_score"]).iloc[idx])
                    if "adherence_score" in df.columns
                    else None,
                    "relevance_score": float(to_float(df["relevance_score"]).iloc[idx])
                    if "relevance_score" in df.columns
                    else None,
                    "question": str(row.get("question", ""))[:300],
                    "response": str(row.get("response", ""))[:300],
                    "documents_head": docs_text,
                }

            spot_rows[name] = {"lowest_utilization": _example(low_idx), "highest_utilization": _example(high_idx)}

    # Write outputs
    pd.DataFrame(dist_rows).to_csv(OUT_DIR / "audit_ragbench_distribution.csv", index=False)
    pd.DataFrame(thresh_rows).to_csv(OUT_DIR / "audit_ragbench_threshold_sweep.csv", index=False)
    (OUT_DIR / "audit_ragbench_spotcheck.json").write_text(json.dumps(spot_rows, indent=2))
    (OUT_DIR / "audit_ragbench_summary.json").write_text(json.dumps(summary, indent=2))

    # Print compact summary
    print("\n=== Distribution ===")
    print(pd.DataFrame(dist_rows)[["dataset", "metric", "min", "median", "p75", "max", "mean"]]
          .to_string(index=False))
    print("\n=== Threshold sweep (absolute thresholds, fail = score < threshold) ===")
    abs_only = pd.DataFrame(thresh_rows)
    abs_pivot = (abs_only[abs_only["kind"] == "absolute"]
                 .pivot_table(index=["dataset", "metric"], columns="threshold", values="fail_rate_below"))
    print(abs_pivot.to_string())
    print("\n=== Threshold sweep (percentile thresholds, fail = score below percentile) ===")
    pct_only = abs_only[abs_only["kind"].str.startswith("percentile")]
    pct_pivot = pct_only.pivot_table(index=["dataset", "metric"], columns="kind", values="fail_rate_below")
    print(pct_pivot.to_string())

    print("\n=== Orientation spot-check (utilization_score) ===")
    for ds, ex in spot_rows.items():
        print(f"\n[{ds}] LOWEST utilization (score={ex['lowest_utilization']['utilization_score']:.3f})")
        print(f"  Q: {ex['lowest_utilization']['question']!r}")
        print(f"  A: {ex['lowest_utilization']['response']!r}")
        print(f"  Adherence: {ex['lowest_utilization']['adherence_score']}, Relevance: {ex['lowest_utilization']['relevance_score']:.3f}")
        print(f"\n[{ds}] HIGHEST utilization (score={ex['highest_utilization']['utilization_score']:.3f})")
        print(f"  Q: {ex['highest_utilization']['question']!r}")
        print(f"  A: {ex['highest_utilization']['response']!r}")
        print(f"  Adherence: {ex['highest_utilization']['adherence_score']}, Relevance: {ex['highest_utilization']['relevance_score']:.3f}")

    # LaTeX: appendix table for thresholds
    rows = [
        r"\begin{table}[t]",
        r"\caption{Score-orientation and threshold-sensitivity audit for the RAGBench judges referenced in Section~\ref{sec:diagnostic-results}. The relevance and utilization judges are reported on a fraction-of-context scale and never approach $1.0$ on these subsets (max $0.35$ for TechQA utilization), so an absolute threshold of $0.5$ -- inherited from a different scoring convention -- yields fail rates of $100\%$ purely as a scale artifact, not as a degenerate judge. Per-dataset percentile thresholds are scale-invariant and produce informative partitions; the continuous Spearman correlations in Section~\ref{sec:diagnostic-results} avoid this issue entirely.}",
        r"\label{tab:ragbench-orientation-audit}",
        r"\centering\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{l l c c c c c c}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{Distribution} & \multicolumn{3}{c}{Fail rate ($<$ threshold)} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Dataset & Metric & median & P75 & max & $<0.5$ & $<\text{median}$ & $<\text{P25}$ \\",
        r"\midrule",
    ]
    abs_lookup = {(r["dataset"], r["metric"], r["threshold"]): r["fail_rate_below"]
                  for r in thresh_rows if r["kind"] == "absolute"}
    pct_lookup = {(r["dataset"], r["metric"], r["kind"]): r["fail_rate_below"]
                  for r in thresh_rows if r["kind"].startswith("percentile")}
    for d in dist_rows:
        ds, m = d["dataset"], d["metric"]
        if m == "completeness_score":
            continue  # condense table
        rows.append(
            f"{ds} & {m.replace('_score','').capitalize()} & "
            f"${d['median']:.3f}$ & ${d['p75']:.3f}$ & ${d['max']:.3f}$ & "
            f"${abs_lookup.get((ds, m, 0.5), float('nan')) * 100:.1f}\\%$ & "
            f"${pct_lookup.get((ds, m, 'percentile_p50'), float('nan')) * 100:.1f}\\%$ & "
            f"${pct_lookup.get((ds, m, 'percentile_p25'), float('nan')) * 100:.1f}\\%$ \\\\"
        )
    rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / "tab_ragbench_orientation_audit.tex").write_text("\n".join(rows) + "\n")

    print("\nWrote:")
    for f in [
        "audit_ragbench_distribution.csv",
        "audit_ragbench_threshold_sweep.csv",
        "audit_ragbench_spotcheck.json",
        "audit_ragbench_summary.json",
        "tab_ragbench_orientation_audit.tex",
    ]:
        print(f"  {OUT_DIR / f}")


if __name__ == "__main__":
    main()
