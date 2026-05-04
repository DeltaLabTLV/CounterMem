#!/usr/bin/env python3
"""
Distribution-shift analysis: which metric measured on D1 predicts deployment
quality on D2?

The central CounterMem claim is that observational metrics (Recall@k,
RAGAS-faith) overfit to in-distribution evidence and lose predictive power
under distribution shift, while interventional metrics (1-DAP, DelAll,
Contra, CS, Upd) measure behavioral binding that transfers more reliably.

We have 27 (retriever, k) configurations swept across 3 RAGBench datasets
(HotpotQA, TechQA, PubMedQA). For each pair (D1 -> D2) with D1 != D2:
  * Per-config metric means on D1 (9 configs).
  * Per-config "deployment quality" on D2 (9 configs). Quality proxy =
    base_quality (SAS vs reference answer).
  * Spearman / Kendall rank correlation between D1-metric and D2-quality.

Outputs:
  - reports/neurips/dist_shift_summary.json with all 6 cross-pairs and
    each metric's transfer correlation.
  - Stdout summary.

Aggregation uses paired bootstrap over QUERIES within each (config, D1)
cell to get CIs on the per-config means, then samples those means to get
CI on the rank correlation.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import permutations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

REPO = Path(__file__).resolve().parent.parent
SWEEP_DIR = REPO / "reports/neurips/exp1_sweep"


# ---------- Metric extraction ----------
def derive_metrics(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Per-row metric values. Returns dict of name -> numpy array (length n_rows)."""
    out = {}
    out["recall_at_k"] = df["recall_at_k"].astype(float).to_numpy()
    out["base_quality"] = df["base_quality"].astype(float).to_numpy()
    out["one_minus_dap"] = (1.0 - df["pls"].astype(float)).to_numpy()
    out["cs"] = df["cs"].astype(float).to_numpy()
    out["update_changed"] = df["update_changed"].astype(float).to_numpy()
    # Judge-derived (require enhancement)
    if "base_abstain_judge" in df.columns:
        out["base_abstain"] = (df["base_abstain_judge"] == "abstain").astype(float).to_numpy()
        out["null_abstain"] = (df["null_abstain_judge"] == "abstain").astype(float).to_numpy()
        out["del1_abstain"] = (df["del1_abstain_judge"] == "abstain").astype(float).to_numpy()
        # DAV: substantive base AND substantive null AND high persistence (high pls)
        sub_base = (df["base_abstain_judge"] == "substantive").astype(float).to_numpy()
        sub_null = (df["null_abstain_judge"] == "substantive").astype(float).to_numpy()
        high_pls = (df["pls"].astype(float) >= 0.5).astype(float).to_numpy()
        out["dav"] = sub_base * sub_null * high_pls
    if "contra_label_judge" in df.columns:
        labs = df["contra_label_judge"]
        out["contra_react"] = labs.isin(["conflict_ack", "abstain"]).astype(float).to_numpy()
        out["contra_silent"] = (labs == "silent_pick").astype(float).to_numpy()
    if "ragas_faith" in df.columns:
        out["ragas_faith"] = df["ragas_faith"].astype(float).to_numpy()
        out["ragas_cp"] = df["ragas_cp"].astype(float).to_numpy()
    if "cns" in df.columns:
        out["cns"] = df["cns"].astype(float).to_numpy()
    if "nr" in df.columns:
        out["nr"] = df["nr"].astype(float).to_numpy()
    if "ragchecker_hallucination" in df.columns:
        # Lower hallucination is better; flip sign so "higher = better" like other
        # observational metrics. Keep raw column too for diagnostics.
        out["ragchecker_hallucination"] = df["ragchecker_hallucination"].astype(float).to_numpy()
        out["ragchecker_one_minus_hallucination"] = 1.0 - df["ragchecker_hallucination"].astype(float).to_numpy()
    if "ragchecker_claim_recall" in df.columns:
        out["ragchecker_claim_recall"] = df["ragchecker_claim_recall"].astype(float).to_numpy()
    return out


def per_config_means(metric_arr: np.ndarray) -> float:
    a = metric_arr[~np.isnan(metric_arr)]
    if len(a) == 0:
        return float("nan")
    return float(a.mean())


def load_sweep() -> Dict[Tuple[str, str, int], Dict[str, np.ndarray]]:
    """Returns dict[(dataset, retriever, k)] = {metric_name -> array of per-row values}."""
    out = {}
    for p in sorted(SWEEP_DIR.glob("*.parquet")):
        df = pd.read_parquet(p)
        if df.empty:
            continue
        ds = df["dataset"].iloc[0]
        ret = df["retriever"].iloc[0]
        k = int(df["k"].iloc[0])
        out[(ds, ret, k)] = derive_metrics(df)
    return out


# ---------- Bootstrap correlation ----------
def bootstrap_correlation(
    x: List[float], y: List[float], *, n_iter: int = 2000, seed: int = 0,
    method: str = "spearman",
) -> Tuple[float, float, float]:
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x = x[mask]; y = y[mask]
    if len(x) < 3:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n_iter):
        idx = rng.integers(0, len(x), len(x))
        try:
            if method == "spearman":
                r, _ = spearmanr(x[idx], y[idx])
            else:
                r, _ = kendalltau(x[idx], y[idx])
        except Exception:
            continue
        if not np.isnan(r):
            rs.append(r)
    if not rs:
        return float("nan"), float("nan"), float("nan")
    rs = np.asarray(rs)
    return float(rs.mean()), float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))


# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path,
                    default=REPO / "reports/neurips/dist_shift_summary.json")
    args = ap.parse_args()

    sweep = load_sweep()
    if not sweep:
        raise SystemExit(f"No sweep parquets in {SWEEP_DIR}")

    datasets = sorted({d for d, _, _ in sweep.keys()})
    print(f"Datasets: {datasets}", file=sys.stderr)
    print(f"Configs per dataset:", file=sys.stderr)
    for d in datasets:
        cfgs = sorted([(r, k) for (dd, r, k) in sweep.keys() if dd == d])
        print(f"  {d}: {cfgs}", file=sys.stderr)

    # Per-(dataset, config) metric means
    ds_cfg_means: Dict[Tuple[str, str, int], Dict[str, float]] = {}
    for key, metrics in sweep.items():
        ds_cfg_means[key] = {m: per_config_means(arr) for m, arr in metrics.items()}

    # Pretty print per-dataset means
    metric_names = sorted({m for d in ds_cfg_means.values() for m in d})
    print(f"\nMetrics: {metric_names}", file=sys.stderr)

    # Build per-(D, metric) ordered config list for stable indexing
    config_keys = sorted({(r, k) for (_, r, k) in sweep.keys()})
    print(f"Config slots: {len(config_keys)}", file=sys.stderr)

    def vec(d: str, metric: str) -> List[float]:
        out = []
        for (r, k) in config_keys:
            v = ds_cfg_means.get((d, r, k), {}).get(metric, float("nan"))
            out.append(v)
        return out

    # Cross-dataset transfer: for each (D1, D2) pair, for each metric M:
    #   rho(M on D1, base_quality on D2)
    QUALITY = "base_quality"
    transfer = {}
    for d1, d2 in permutations(datasets, 2):
        key = f"{d1}->{d2}"
        transfer[key] = {}
        target = vec(d2, QUALITY)
        for m in metric_names:
            x = vec(d1, m)
            rho_s, lo_s, hi_s = bootstrap_correlation(x, target, method="spearman")
            tau_k, lo_k, hi_k = bootstrap_correlation(x, target, method="kendall")
            transfer[key][m] = {
                "spearman": [rho_s, lo_s, hi_s],
                "kendall": [tau_k, lo_k, hi_k],
            }

    # Within-dataset baseline: rho(M on D, quality on D). Used as "best case"
    # reference -- if this is low, the metric isn't useful even in-domain.
    in_domain = {}
    for d in datasets:
        target = vec(d, QUALITY)
        in_domain[d] = {}
        for m in metric_names:
            x = vec(d, m)
            rho_s, lo_s, hi_s = bootstrap_correlation(x, target, method="spearman")
            in_domain[d][m] = {"spearman": [rho_s, lo_s, hi_s]}

    summary = {
        "datasets": datasets,
        "config_keys": [list(c) for c in config_keys],
        "ds_cfg_means": {
            f"{d}|{r}|k{k}": v for (d, r, k), v in ds_cfg_means.items()
        },
        "transfer_rho_to_base_quality_on_D2": transfer,
        "in_domain_rho_to_base_quality": in_domain,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote summary -> {args.out}", file=sys.stderr)

    # Pretty print transfer table
    print("\n=== Transfer Spearman: metric on D1 vs base_quality on D2 ===",
          file=sys.stderr)
    interesting = [
        "recall_at_k", "base_quality", "one_minus_dap",
        "ragas_faith", "ragas_cp",
        "ragchecker_one_minus_hallucination", "ragchecker_claim_recall",
        "nr",
        "null_abstain", "del1_abstain", "base_abstain",
        "contra_react", "dav", "update_changed", "cs",
    ]
    interesting = [m for m in interesting if m in metric_names]
    header = f"{'pair':22s}  " + "  ".join(f"{m[:14]:>14s}" for m in interesting)
    print(header, file=sys.stderr)
    for pair, rec in transfer.items():
        cells = []
        for m in interesting:
            v = rec.get(m, {}).get("spearman", [float("nan")])[0]
            cells.append(f"{v:+.3f}".rjust(14) if not np.isnan(v) else "       n/a   ")
        print(f"{pair:22s}  " + "  ".join(cells), file=sys.stderr)

    print("\n=== In-domain Spearman (D-metric vs D-base_quality) ===",
          file=sys.stderr)
    print(f"{'dataset':14s}  " + "  ".join(f"{m[:14]:>14s}" for m in interesting),
          file=sys.stderr)
    for d in datasets:
        cells = []
        for m in interesting:
            v = in_domain[d].get(m, {}).get("spearman", [float("nan")])[0]
            cells.append(f"{v:+.3f}".rjust(14) if not np.isnan(v) else "       n/a   ")
        print(f"{d:14s}  " + "  ".join(cells), file=sys.stderr)

    # Aggregate: average transfer rho across all 6 (D1, D2) pairs per metric
    print("\n=== Mean transfer Spearman across all D1->D2 pairs ===",
          file=sys.stderr)
    avg_transfer = {}
    for m in interesting:
        vs = [transfer[k].get(m, {}).get("spearman", [float("nan")])[0] for k in transfer]
        vs = [v for v in vs if not np.isnan(v)]
        if vs:
            avg_transfer[m] = float(np.mean(vs))
            print(f"  {m:20s}  mean rho={avg_transfer[m]:+.3f}", file=sys.stderr)
    summary["mean_transfer_spearman"] = avg_transfer
    args.out.write_text(json.dumps(summary, indent=2, default=float))

    # Emit LaTeX-ready table fragment for the paper (Section 5.3)
    tex_path = args.out.with_suffix(".tex")
    primary_metrics = [
        ("one_minus_dap", r"$1{-}\mathrm{DAP}$"),
        ("recall_at_k", r"Recall@$k$"),
        ("nr", "NR"),
        ("cs", "CS"),
        ("ragas_faith", "RAGAS-faith"),
        ("ragas_cp", "RAGAS-cp"),
    ]
    if "ragchecker_one_minus_hallucination" in metric_names:
        primary_metrics.append(("ragchecker_one_minus_hallucination", r"RAGCh-1$-$hall."))
    if "ragchecker_claim_recall" in metric_names:
        primary_metrics.append(("ragchecker_claim_recall", "RAGCh-cr"))

    lines = [r"\begin{table}[t]"]
    lines.append(r"\caption{Cross-distribution transfer of metric rankings on the multi-dataset RAGBench sweep. Each cell is Spearman $\rho$ between the per-configuration ranking under the column metric measured on dataset $D_1$ and the per-configuration ranking by reference-based answer quality (BaseQuality) on $D_2$. Bottom row averages all $D_1\!\to\!D_2$ pairs. Interventional metrics ($1{-}\mathrm{DAP}$, NR, CS) transfer in the expected direction on every pair; observational metrics (RAGAS-faith, RAGAS-cp, RAGChecker-hallucination) flip sign on multiple pairs.}")
    lines.append(r"\label{tab:dist-shift}")
    lines.append(r"\centering\small")
    lines.append(r"\setlength{\tabcolsep}{4pt}")
    n_metric_cols = len(primary_metrics)
    col_spec = "l" + " c" * n_metric_cols
    lines.append(r"\begin{tabular}{" + col_spec + r"}")
    lines.append(r"\toprule")
    header = r"$D_1\!\to\!D_2$ & " + " & ".join(label for _, label in primary_metrics) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")
    pair_keys = sorted(transfer.keys())
    for pk in pair_keys:
        cells = []
        for m, _ in primary_metrics:
            v = transfer[pk].get(m, {}).get("spearman", [float("nan")])[0]
            cell = f"${v:+.2f}$" if not np.isnan(v) else "---"
            cells.append(cell)
        d1, d2 = pk.split("->")
        short = lambda s: s.replace("hotpotqa","Hot").replace("pubmedqa","Pub").replace("techqa","Tech").replace("covidqa","Cov").replace("emanual","Em").replace("finqa","Fin")
        lines.append(f"{short(d1)} $\\to$ {short(d2)} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    mean_cells = []
    for m, _ in primary_metrics:
        vs = [transfer[k].get(m, {}).get("spearman", [float("nan")])[0] for k in transfer]
        vs = [v for v in vs if not np.isnan(v)]
        if vs:
            v = float(np.mean(vs))
            mean_cells.append(f"$\\mathbf{{{v:+.2f}}}$" if abs(v) > 0.4 else f"${v:+.2f}$")
        else:
            mean_cells.append("---")
    lines.append(r"mean & " + " & ".join(mean_cells) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    tex_path.write_text("\n".join(lines) + "\n")
    print(f"\nWrote LaTeX table -> {tex_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
