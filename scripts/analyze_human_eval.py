#!/usr/bin/env python3
"""
Analysis for the human-evaluation pilot (Likert + pairwise on ExpertQA).

Inputs (whichever exist):
  reports/neurips/human_eval_prep_full.parquet         -- per-(query,config) metrics
  reports/neurips/human_eval_sample.json               -- Likert sample (90 pairs)
  reports/neurips/human_eval_annotations.json          -- user Likert
  reports/neurips/llm_eval_annotations.json            -- Sonnet Likert
  reports/neurips/pairwise_sample.json                 -- pairwise sample (30 tasks)
  reports/neurips/pairwise_annotations_*.json          -- per-annotator pairwise
  reports/neurips/pairwise_key.json                    -- letter -> config map
  reports/neurips/human_eval_key.json                  -- same for Likert sample

Outputs (printed and saved to JSON):
  - Per-config Likert mean + bootstrap CI per annotator (user, sonnet)
  - Per-config Borda points per annotator (user, wife, sonnet) on pairwise
  - Per-config win-rate per pair per annotator
  - Inter-annotator agreement:
      Likert: Spearman per-pair user-vs-sonnet, rank correlation between
              per-config means
      Pairwise: agreement-rate on full ranking, Kendall tau, % pair-level agreement
  - Per-config metric means (recall, 1-DAP, ref_SAS, RAGAS-faith, RAGAS-cp)
  - Ranking comparison: which metric's per-config ranking matches each
    annotator's per-config ranking best (Kendall tau on 3 config-points)
  - Per-query Spearman of metrics vs human Likert

Saves all numbers to reports/neurips/human_eval_summary.json.
Generates NO paper tables -- I will discuss numbers with the user before
producing any LaTeX.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

REPO = Path(__file__).resolve().parent.parent
NEURIPS = REPO / "reports/neurips"


# ---------- bootstrap helpers ----------
def bootstrap_mean(values, n_iter=2000, seed=0):
    a = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))],
                   dtype=float)
    if len(a) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_iter):
        idx = rng.integers(0, len(a), len(a))
        means.append(a[idx].mean())
    means = np.asarray(means)
    return float(means.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_proportion(events, n_iter=2000, seed=0):
    """events: list of 0/1. Returns (mean, lo, hi)."""
    return bootstrap_mean([float(x) for x in events], n_iter=n_iter, seed=seed)


def bootstrap_spearman(x, y, n_iter=2000, seed=0):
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
    if not rhos:
        return float("nan"), float("nan"), float("nan")
    rhos = np.asarray(rhos)
    return float(rhos.mean()), float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))


# ---------- I/O helpers ----------
def load_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except Exception as exc:
        print(f"[warn] {path}: {exc}", file=sys.stderr)
        return None


# ---------- Likert analysis ----------
def analyze_likert(prep, sample, ann, key, name):
    """Returns dict: per_config_mean, per_config_rho_with_metrics, raw items."""
    if not (sample and ann and key):
        return None
    letter_to_cfg = key["letter_to_cfg"]
    pair_id_to_meta = {str(p["pair_id"]): p for p in sample}

    items = []  # list of (row_idx, config, rating)
    for pid, rec in ann.items():
        r = rec.get("rating")
        if r is None or r == "skip":
            continue
        meta = pair_id_to_meta.get(str(pid))
        if not meta:
            continue
        cfg = meta["config_real"]
        try:
            r = float(r)
        except (TypeError, ValueError):
            continue
        items.append((meta["row_idx"], cfg, r))

    per_cfg_ratings: Dict[str, List[float]] = defaultdict(list)
    for _, cfg, r in items:
        per_cfg_ratings[cfg].append(r)
    per_cfg_mean = {}
    for cfg, vs in per_cfg_ratings.items():
        m, lo, hi = bootstrap_mean(vs)
        per_cfg_mean[cfg] = {"n": len(vs), "mean": m, "ci_lo": lo, "ci_hi": hi}

    # Per-config metric means (joined with prep)
    metrics = ["recall_at_k", "one_minus_dap", "ref_sas", "ragas_faith", "ragas_cp"]
    cfg_metric_means = {}
    for cfg in sorted(prep["config"].unique()):
        sub = prep[prep["config"] == cfg]
        cfg_metric_means[cfg] = {m: float(sub[m].astype(float).mean())
                                 for m in metrics if m in sub.columns}

    # Per-query rating vs metric Spearman, per config
    per_cfg_per_metric_rho = {}
    for cfg in sorted(per_cfg_ratings):
        per_cfg_per_metric_rho[cfg] = {}
        sub = prep[prep["config"] == cfg].set_index("row_idx")
        for m in metrics:
            if m not in sub.columns:
                continue
            xs, ys = [], []
            for ridx, c, r in items:
                if c != cfg:
                    continue
                if ridx in sub.index:
                    val = sub.at[ridx, m]
                    if isinstance(val, pd.Series):
                        val = val.iloc[0]
                    val = float(val)
                    if not np.isnan(val):
                        xs.append(val); ys.append(r)
            rho, lo, hi = bootstrap_spearman(xs, ys)
            per_cfg_per_metric_rho[cfg][m] = {"n": len(xs), "rho": rho, "lo": lo, "hi": hi}

    # Config-level Kendall tau between annotator ranking and metric rankings
    configs_sorted = sorted(per_cfg_mean)
    if len(configs_sorted) >= 3:
        ann_vec = [per_cfg_mean[c]["mean"] for c in configs_sorted]
        cfg_metric_taus = {}
        for m in metrics:
            mvec = [cfg_metric_means[c].get(m) for c in configs_sorted]
            if any(v is None for v in mvec):
                continue
            tau, p = kendalltau(ann_vec, mvec)
            cfg_metric_taus[m] = {"tau": float(tau) if not np.isnan(tau) else None,
                                  "p": float(p) if not np.isnan(p) else None,
                                  "ranking_match_signs": bool(
                                      np.sign(np.diff(ann_vec)).tolist() == np.sign(np.diff(mvec)).tolist()
                                  )}
    else:
        cfg_metric_taus = {}

    return {
        "annotator": name,
        "n_items": len(items),
        "per_cfg_mean": per_cfg_mean,
        "per_cfg_metric_means": cfg_metric_means,
        "per_cfg_per_metric_rho": per_cfg_per_metric_rho,
        "config_level_kendall_vs_metrics": cfg_metric_taus,
    }


def likert_iaa(ann_a, ann_b, sample, label_a, label_b):
    """Pair-by-pair Spearman + agreement rate (exact + within-1) between two Likert annotators."""
    if not (ann_a and ann_b and sample):
        return None
    pid_meta = {str(p["pair_id"]): p for p in sample}
    xs, ys = [], []
    for pid in pid_meta:
        ra = ann_a.get(pid, {}).get("rating")
        rb = ann_b.get(pid, {}).get("rating")
        if ra in (None, "skip") or rb in (None, "skip"):
            continue
        try:
            xs.append(float(ra)); ys.append(float(rb))
        except (TypeError, ValueError):
            continue
    if len(xs) < 3:
        return None
    rho, lo, hi = bootstrap_spearman(xs, ys)
    exact = sum(1 for a, b in zip(xs, ys) if a == b) / len(xs)
    within1 = sum(1 for a, b in zip(xs, ys) if abs(a - b) <= 1) / len(xs)
    return {
        "label_a": label_a, "label_b": label_b, "n": len(xs),
        "spearman_rho": rho, "ci_lo": lo, "ci_hi": hi,
        "exact_agreement": exact, "within_1_agreement": within1,
    }


# ---------- Pairwise analysis ----------
def analyze_pairwise(prep, sample, ann, key, name):
    if not (sample and ann and key):
        return None
    tasks_by_id = {str(t["task_id"]): t for t in sample}

    items = []  # (task_id, ranking_letters_or_EQUAL)
    for tid, rec in ann.items():
        r = rec.get("ranking")
        if r is None:
            continue
        items.append((tid, r))

    # Per-config Borda + win rate per pair
    cfg_letters = list(key["letter_to_cfg"].keys())
    borda = {l: 0.0 for l in cfg_letters}
    pair_wins = {(a, b): {"a_wins": 0, "b_wins": 0, "ties": 0}
                 for a, b in itertools.combinations(sorted(cfg_letters), 2)}

    n_strict = 0
    n_equal = 0
    for tid, ranking in items:
        if ranking == "EQUAL":
            n_equal += 1
            for l in cfg_letters:
                borda[l] += 1.0  # average of 1+1+1/3 ranks
            for (a, b) in pair_wins:
                pair_wins[(a, b)]["ties"] += 1
            continue
        n_strict += 1
        # ranking is list like ["C", "B", "A"]: 1st, 2nd, 3rd
        if len(ranking) == 3:
            borda[ranking[0]] += 2
            borda[ranking[1]] += 1
        # pairwise wins
        rank_pos = {l: i for i, l in enumerate(ranking)}
        for (a, b) in pair_wins:
            if rank_pos.get(a, 99) < rank_pos.get(b, 99):
                pair_wins[(a, b)]["a_wins"] += 1
            elif rank_pos.get(b, 99) < rank_pos.get(a, 99):
                pair_wins[(a, b)]["b_wins"] += 1

    per_cfg = {}
    letter_to_cfg = key["letter_to_cfg"]
    for l, pts in borda.items():
        cfg_real = letter_to_cfg[l]
        per_cfg[cfg_real] = {"letter": l, "borda": float(pts), "n_items": len(items)}

    # Per-config win-rate over pair items (probability of being preferred over other config)
    pair_winrate = {}
    for (a, b), v in pair_wins.items():
        total = v["a_wins"] + v["b_wins"] + v["ties"]
        if total == 0:
            continue
        a_cfg = letter_to_cfg[a]
        b_cfg = letter_to_cfg[b]
        # bootstrap CI on a_wins / (a_wins + b_wins) excluding ties
        # plus include ties as 0.5 each
        events_a = [1.0] * v["a_wins"] + [0.5] * v["ties"] + [0.0] * v["b_wins"]
        m, lo, hi = bootstrap_proportion(events_a)
        pair_winrate[f"{a_cfg}_vs_{b_cfg}"] = {
            "a_wins": v["a_wins"], "b_wins": v["b_wins"], "ties": v["ties"],
            "a_winrate": m, "ci_lo": lo, "ci_hi": hi,
        }

    # Per-config metric means (same as Likert function)
    metrics = ["recall_at_k", "one_minus_dap", "ref_sas", "ragas_faith", "ragas_cp"]
    cfg_metric_means = {}
    for cfg in sorted(prep["config"].unique()):
        sub = prep[prep["config"] == cfg]
        cfg_metric_means[cfg] = {m: float(sub[m].astype(float).mean())
                                 for m in metrics if m in sub.columns}

    # Config-level Kendall tau between Borda ranking and metric rankings
    configs_sorted = sorted(per_cfg)
    if len(configs_sorted) >= 3:
        ann_vec = [per_cfg[c]["borda"] for c in configs_sorted]
        cfg_metric_taus = {}
        for m in metrics:
            mvec = [cfg_metric_means[c].get(m) for c in configs_sorted]
            if any(v is None for v in mvec):
                continue
            tau, p = kendalltau(ann_vec, mvec)
            cfg_metric_taus[m] = {
                "tau": float(tau) if not np.isnan(tau) else None,
                "p": float(p) if not np.isnan(p) else None,
                "ranking_match_signs": bool(
                    np.sign(np.diff(ann_vec)).tolist() == np.sign(np.diff(mvec)).tolist()
                )
            }
    else:
        cfg_metric_taus = {}

    return {
        "annotator": name,
        "n_items": len(items),
        "n_strict": n_strict, "n_equal": n_equal,
        "per_cfg": per_cfg,
        "pair_winrate": pair_winrate,
        "per_cfg_metric_means": cfg_metric_means,
        "config_level_kendall_vs_metrics": cfg_metric_taus,
    }


def pairwise_iaa(ann_a, ann_b, sample, label_a, label_b):
    if not (ann_a and ann_b and sample):
        return None
    tasks = {str(t["task_id"]): t for t in sample}
    full_match = 0
    pair_match_total = 0
    pair_match_count = 0
    n = 0
    for tid in tasks:
        ra = ann_a.get(tid, {}).get("ranking")
        rb = ann_b.get(tid, {}).get("ranking")
        if ra is None or rb is None:
            continue
        n += 1
        if ra == rb:
            full_match += 1
        # pairwise concordance: for each pair of cards, do annotators agree on preference?
        if ra != "EQUAL" and rb != "EQUAL" and len(ra) == 3 and len(rb) == 3:
            for x, y in itertools.combinations(ra, 2):
                pa = ra.index(x) < ra.index(y)
                pb = rb.index(x) < rb.index(y) if x in rb and y in rb else None
                if pb is not None:
                    pair_match_total += 1
                    if pa == pb:
                        pair_match_count += 1
    if n == 0:
        return None
    return {
        "label_a": label_a, "label_b": label_b, "n_tasks": n,
        "full_ranking_match_rate": full_match / n,
        "pair_concordance_rate": (pair_match_count / pair_match_total) if pair_match_total else None,
        "n_pair_comparisons": pair_match_total,
    }


# ---------- Main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", type=Path, default=NEURIPS / "human_eval_prep_full.parquet")
    ap.add_argument("--likert-sample", type=Path, default=NEURIPS / "human_eval_sample.json")
    ap.add_argument("--likert-key", type=Path, default=NEURIPS / "human_eval_key.json")
    ap.add_argument("--likert-user", type=Path, default=NEURIPS / "human_eval_annotations.json")
    ap.add_argument("--likert-sonnet", type=Path, default=NEURIPS / "llm_eval_annotations.json")
    ap.add_argument("--pairwise-sample", type=Path, default=NEURIPS / "pairwise_sample.json")
    ap.add_argument("--pairwise-key", type=Path, default=NEURIPS / "pairwise_key.json")
    ap.add_argument("--out", type=Path, default=NEURIPS / "human_eval_summary.json")
    args = ap.parse_args()

    if not args.prep.exists():
        raise SystemExit(f"prep parquet missing: {args.prep}")
    prep = pd.read_parquet(args.prep)
    prep = prep[prep.get("stage_error", pd.Series([None] * len(prep))).isna()].copy()

    likert_sample = load_json(args.likert_sample)
    likert_key = load_json(args.likert_key)
    likert_user = load_json(args.likert_user)
    likert_sonnet = load_json(args.likert_sonnet)
    pairwise_sample = load_json(args.pairwise_sample)
    pairwise_key = load_json(args.pairwise_key)

    pairwise_anns = {}
    for path in sorted(NEURIPS.glob("pairwise_annotations_*.json")):
        name = path.stem.replace("pairwise_annotations_", "")
        ann = load_json(path)
        if ann:
            pairwise_anns[name] = ann

    summary = {"prep": {"n_rows": len(prep), "configs": sorted(prep["config"].unique())}}

    # Likert
    summary["likert"] = {}
    if likert_user:
        summary["likert"]["user"] = analyze_likert(prep, likert_sample, likert_user, likert_key, "user")
    if likert_sonnet:
        summary["likert"]["sonnet"] = analyze_likert(prep, likert_sample, likert_sonnet, likert_key, "sonnet")
    if likert_user and likert_sonnet:
        summary["likert"]["iaa_user_sonnet"] = likert_iaa(
            likert_user, likert_sonnet, likert_sample, "user", "sonnet"
        )

    # Pairwise
    summary["pairwise"] = {}
    for name, ann in pairwise_anns.items():
        summary["pairwise"][name] = analyze_pairwise(prep, pairwise_sample, ann, pairwise_key, name)
    # IAA: all pairs of annotators
    iaa_list = []
    names = list(pairwise_anns.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            res = pairwise_iaa(pairwise_anns[names[i]], pairwise_anns[names[j]],
                               pairwise_sample, names[i], names[j])
            if res:
                iaa_list.append(res)
    summary["pairwise"]["iaa"] = iaa_list

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, default=float))
    print(f"\nWrote summary -> {args.out}", file=sys.stderr)

    # Pretty print key sections
    def fmt_pcfg(d, value_key):
        return ", ".join(f"{c}={d[c][value_key]:.3f}" for c in sorted(d))

    print("\n=== Per-config metric means ===", file=sys.stderr)
    if "user" in summary["likert"] and summary["likert"]["user"]:
        cmm = summary["likert"]["user"]["per_cfg_metric_means"]
    elif pairwise_anns:
        first = next(iter(pairwise_anns))
        cmm = summary["pairwise"][first]["per_cfg_metric_means"]
    else:
        cmm = {}
    for cfg in sorted(cmm):
        print(f"  {cfg:10s}", end="")
        for m, v in cmm[cfg].items():
            print(f"  {m}={v:.3f}", end="")
        print(file=sys.stderr)

    print("\n=== Likert per-config means ===", file=sys.stderr)
    for ann_name in ["user", "sonnet"]:
        d = summary["likert"].get(ann_name)
        if d:
            print(f"\n  {ann_name} (n_items={d['n_items']}):", file=sys.stderr)
            for cfg, v in d["per_cfg_mean"].items():
                print(f"    {cfg:10s}  mean={v['mean']:.3f}  CI=[{v['ci_lo']:.3f},{v['ci_hi']:.3f}]  n={v['n']}",
                      file=sys.stderr)
            print(f"    Kendall tau vs metric rankings (3 configs):", file=sys.stderr)
            for m, t in d["config_level_kendall_vs_metrics"].items():
                tau = t["tau"]
                tau_str = f"{tau:+.3f}" if tau is not None else "n/a"
                print(f"      {m:20s}  tau={tau_str}  matches_signs={t['ranking_match_signs']}",
                      file=sys.stderr)

    if summary["likert"].get("iaa_user_sonnet"):
        i = summary["likert"]["iaa_user_sonnet"]
        print(f"\n  IAA user-vs-sonnet (Likert): rho={i['spearman_rho']:.3f} [{i['ci_lo']:.3f},{i['ci_hi']:.3f}]  exact={i['exact_agreement']:.2f}  within-1={i['within_1_agreement']:.2f}  n={i['n']}",
              file=sys.stderr)

    print("\n=== Pairwise per-config Borda ===", file=sys.stderr)
    for ann_name, d in summary["pairwise"].items():
        if ann_name == "iaa" or not d:
            continue
        print(f"\n  {ann_name} (n={d['n_items']}, strict={d['n_strict']}, equal={d['n_equal']}):",
              file=sys.stderr)
        for cfg, v in sorted(d["per_cfg"].items(), key=lambda x: -x[1]["borda"]):
            print(f"    {cfg:10s} (#{v['letter']}) Borda={v['borda']:.1f}", file=sys.stderr)
        print(f"    Pair winrates:", file=sys.stderr)
        for pair, v in d["pair_winrate"].items():
            print(f"      {pair:30s}  a_winrate={v['a_winrate']:.3f} [{v['ci_lo']:.2f},{v['ci_hi']:.2f}]  (a:{v['a_wins']}, b:{v['b_wins']}, t:{v['ties']})",
                  file=sys.stderr)
        print(f"    Kendall tau vs metric rankings (3 configs):", file=sys.stderr)
        for m, t in d["config_level_kendall_vs_metrics"].items():
            tau = t["tau"]
            tau_str = f"{tau:+.3f}" if tau is not None else "n/a"
            print(f"      {m:20s}  tau={tau_str}  matches_signs={t['ranking_match_signs']}",
                  file=sys.stderr)

    if summary["pairwise"].get("iaa"):
        print(f"\n=== Pairwise IAA ===", file=sys.stderr)
        for i in summary["pairwise"]["iaa"]:
            pc = i.get("pair_concordance_rate")
            pc_str = f"{pc:.3f}" if pc is not None else "n/a"
            print(f"  {i['label_a']:8s} vs {i['label_b']:8s}  full={i['full_ranking_match_rate']:.3f}  pair_concordance={pc_str}  n={i['n_tasks']}",
                  file=sys.stderr)


if __name__ == "__main__":
    main()
