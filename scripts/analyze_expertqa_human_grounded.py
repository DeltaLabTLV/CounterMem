#!/usr/bin/env python3
"""
Analysis for the ExpertQA human-grounded sweep.

Produces:
  1. Per-query Spearman correlations of (Recall@k, 1-DAP, ref_SAS) with
     human_support_ratio under each configuration. Direct answer to:
     "which metric tracks human judgement at the per-query level on a
     given config".
  2. Per-config means with bootstrap CIs.
  3. Kendall tau between metric rankings over the 9 configurations.
  4. Identification of the most informative pair of configurations:
     the pair on which Recall@k and 1-DAP rank in OPPOSITE order. This
     is the natural target for an optional human-evaluation pilot.
  5. LaTeX table fragment for the paper.
"""
from __future__ import annotations

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr


def bootstrap_mean(values, n_iter: int = 2000, seed: int = 0):
    a = np.asarray([v for v in values if not np.isnan(v)], dtype=float)
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_iter):
        idx = rng.integers(0, len(a), len(a))
        means.append(a[idx].mean())
    means = np.asarray(means)
    return float(means.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_spearman(x, y, n_iter: int = 2000, seed: int = 0):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mask = ~(np.isnan(x) | np.isnan(y))
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_iter):
        idx = rng.integers(0, len(x), len(x))
        try:
            r, _ = spearmanr(x[idx], y[idx])
        except Exception:
            continue
        if not np.isnan(r):
            rhos.append(r)
    rhos = np.asarray(rhos)
    return float(rhos.mean()), float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("reports/neurips"))
    args = ap.parse_args()

    df = pd.read_parquet(args.input)
    df = df[df.get("stage_error", pd.Series([None] * len(df))).isna()].copy()

    configs = sorted(df["config"].unique())
    print(f"Loaded {len(df)} rows across {len(configs)} configs", file=sys.stderr)

    # === (1) Per-query Spearman of each metric vs human_SR, per config ===
    print("\n=== Per-query Spearman vs human_support_ratio (under each config) ===",
          file=sys.stderr)
    metric_keys = ["recall_at_k", "one_minus_dap", "ref_sas"]
    rho_per_config: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
    for cfg in configs:
        sub = df[df["config"] == cfg]
        hsr = sub["human_support_ratio"].astype(float).values
        rho_per_config[cfg] = {}
        for m in metric_keys:
            if m not in sub.columns:
                rho_per_config[cfg][m] = (float("nan"),) * 3
                continue
            mvals = sub[m].astype(float).values
            r, lo, hi = bootstrap_spearman(mvals, hsr)
            rho_per_config[cfg][m] = (r, lo, hi)
        line = f"  {cfg:12s}"
        for m in metric_keys:
            r, lo, hi = rho_per_config[cfg][m]
            line += f"  {m}={r:+.3f} [{lo:+.3f},{hi:+.3f}]"
        print(line, file=sys.stderr)

    # Aggregate per-metric: mean rho across configs (since human_SR is the
    # same across configs but metric values change, this is a quick summary)
    print("\n=== Mean per-config rho across all configs (per metric) ===",
          file=sys.stderr)
    for m in metric_keys:
        rs = [rho_per_config[c][m][0] for c in configs if not np.isnan(rho_per_config[c][m][0])]
        if rs:
            print(f"  {m:14s} mean rho = {np.mean(rs):+.3f}, range [{min(rs):+.3f}, {max(rs):+.3f}]",
                  file=sys.stderr)

    # === (1b) Direct paired contrast under each config:
    # rho(1-DAP, human) - rho(Recall@k, human) on the same bootstrap resamples.
    # This is the cleanest "which metric is closer to human, per-query" question.
    print("\n=== Paired bootstrap delta: rho(1-DAP, human) - rho(Recall@k, human) ===",
          file=sys.stderr)
    paired_deltas: Dict[str, Tuple[float, float, float]] = {}
    for cfg in configs:
        sub = df[df["config"] == cfg]
        hsr = sub["human_support_ratio"].astype(float).values
        rec = sub["recall_at_k"].astype(float).values
        dap = sub["one_minus_dap"].astype(float).values
        mask = ~(np.isnan(hsr) | np.isnan(rec) | np.isnan(dap))
        h, r, d = hsr[mask], rec[mask], dap[mask]
        if len(h) < 5:
            paired_deltas[cfg] = (float("nan"),) * 3
            continue
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(2000):
            idx = rng.integers(0, len(h), len(h))
            try:
                rho_d, _ = spearmanr(d[idx], h[idx])
                rho_r, _ = spearmanr(r[idx], h[idx])
                if not (np.isnan(rho_d) or np.isnan(rho_r)):
                    diffs.append(rho_d - rho_r)
            except Exception:
                continue
        diffs = np.asarray(diffs)
        delta = (
            float(diffs.mean()),
            float(np.percentile(diffs, 2.5)),
            float(np.percentile(diffs, 97.5)),
        )
        paired_deltas[cfg] = delta
        print(f"  {cfg:12s}  Delta rho = {delta[0]:+.3f}  [{delta[1]:+.3f}, {delta[2]:+.3f}]",
              file=sys.stderr)

    # === (2) Per-config means with bootstrap CI ===
    print("\n=== Per-config means (Recall@k, 1-DAP, ref_SAS, support_proxy) ===",
          file=sys.stderr)
    cfg_means: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
    summary_keys = ["recall_at_k", "one_minus_dap", "ref_sas", "support_proxy", "human_support_ratio"]
    for cfg in configs:
        sub = df[df["config"] == cfg]
        cfg_means[cfg] = {}
        line = f"  {cfg:12s}"
        for k in summary_keys:
            if k not in sub.columns:
                cfg_means[cfg][k] = (float("nan"),) * 3
                continue
            m, lo, hi = bootstrap_mean(sub[k].astype(float).tolist())
            cfg_means[cfg][k] = (m, lo, hi)
            if k != "human_support_ratio":
                line += f"  {k}={m:.3f}"
        print(line, file=sys.stderr)

    # === (3) Kendall tau across all 9 configs between metric rankings ===
    print("\n=== Kendall tau between metric rankings over 9 configs ===",
          file=sys.stderr)

    def cfg_vector(metric):
        return [cfg_means[c][metric][0] for c in configs]

    pairs_tau = {}
    metric_pairs = [("recall_at_k", "one_minus_dap"),
                    ("recall_at_k", "ref_sas"),
                    ("one_minus_dap", "ref_sas")]
    for a, b in metric_pairs:
        x, y = cfg_vector(a), cfg_vector(b)
        tau, p = kendalltau(x, y)
        pairs_tau[(a, b)] = (tau, p)
        print(f"  tau({a}, {b}) = {tau:+.3f}  (p={p:.3f})", file=sys.stderr)

    # === (4) Find informative configuration pair: largest disagreement
    # between Recall@k and 1-DAP rankings ===
    print("\n=== Most informative config pairs (Recall@k vs 1-DAP disagree) ===",
          file=sys.stderr)
    rk = {c: cfg_means[c]["recall_at_k"][0] for c in configs}
    dap = {c: cfg_means[c]["one_minus_dap"][0] for c in configs}
    informative = []
    for a, b in combinations(configs, 2):
        # Rank-direction under each metric
        rec_pref_a = rk[a] > rk[b]
        dap_pref_a = dap[a] > dap[b]
        if rec_pref_a != dap_pref_a:  # disagree
            margin = abs(rk[a] - rk[b]) + abs(dap[a] - dap[b])
            informative.append((a, b, margin, rk[a], rk[b], dap[a], dap[b]))
    informative.sort(key=lambda t: -t[2])  # by combined margin
    if not informative:
        print("  (no disagreement -- both metrics rank the 9 configs identically)",
              file=sys.stderr)
    else:
        for a, b, margin, ra, rb, da, db in informative[:5]:
            recall_pick = a if ra > rb else b
            dap_pick = a if da > db else b
            print(
                f"  {a} vs {b}:  Recall picks {recall_pick} (recall {ra:.3f} vs {rb:.3f}), "
                f"1-DAP picks {dap_pick} (1-DAP {da:.3f} vs {db:.3f})",
                file=sys.stderr,
            )

    # === Save outputs ===
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "configs": configs,
        "rho_per_config": {
            c: {m: list(v) for m, v in d.items()}
            for c, d in rho_per_config.items()
        },
        "paired_deltas_dap_minus_recall": {
            c: list(v) for c, v in paired_deltas.items()
        },
        "cfg_means": {
            c: {k: list(v) for k, v in d.items()}
            for c, d in cfg_means.items()
        },
        "kendall_tau_pairs": {f"{a}|{b}": list(v) for (a, b), v in pairs_tau.items()},
        "informative_pairs": [
            {"a": a, "b": b, "margin": m, "recall_a": ra, "recall_b": rb,
             "dap_a": da, "dap_b": db}
            for a, b, m, ra, rb, da, db in informative
        ],
    }
    json_path = args.out_dir / "expertqa_human_grounded_summary.json"
    json_path.write_text(json.dumps(out, indent=2))
    print(f"\nWrote summary to {json_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
