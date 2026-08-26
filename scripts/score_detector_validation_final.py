#!/usr/bin/env python3
"""
Final detector validation against an ADJUDICATED human gold label.

Gold label per item:
  - items where the two annotators agree  -> the agreed label
  - items where they disagree             -> a third annotator's blind re-label
                                             (human_labels_adjudicator.parquet)
Then report the LLM detector (judge) vs this gold on ALL items per detector:
precision / recall / F1 / binary-kappa on the reported failure class, plus the
4-way agreement and inter-annotator kappa for context.
"""
from __future__ import annotations
from pathlib import Path
import sys
import pandas as pd

D = Path(__file__).resolve().parent.parent / "reports/generalization/detector_validation"
FAIL = {"update-following": {"ignored"},
        "conflict-ack": {"silent_pick", "confident_match"}}


def norm(x): return str(x).strip().lower()


def kappa(h, j):
    n = len(h)
    if n == 0: return float("nan")
    po = sum(a == b for a, b in zip(h, j)) / n
    cats = set(h) | set(j)
    pe = sum((h.count(c) / n) * (j.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def prf_bk(gold, judge, pos):
    n = len(gold)
    tp = sum((j in pos) and (g in pos) for g, j in zip(gold, judge))
    fp = sum((j in pos) and (g not in pos) for g, j in zip(gold, judge))
    fn = sum((j not in pos) and (g in pos) for g, j in zip(gold, judge))
    tn = n - tp - fp - fn
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p and r else float("nan")
    po = (tp + tn) / n
    pg = (tp + fn) / n; pj = (tp + fp) / n
    pe = pg * pj + (1 - pg) * (1 - pj)
    bk = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return p, r, f, bk, tp, fp, fn, tn


def main():
    lab = pd.read_csv(D / "label_me.csv")[["item_id", "detector"]]
    key = pd.read_parquet(D / "key.parquet")
    a1 = pd.read_parquet(D / "human_labels.parquet")[["item_id", "human_label"]].rename(columns={"human_label": "a1"})
    a2 = pd.read_parquet(D / "human_labels_annot2.parquet")[["item_id", "human_label"]].rename(columns={"human_label": "a2"})
    m = lab.merge(a1, on="item_id").merge(a2, on="item_id").merge(key, on="item_id")
    for c in ["a1", "a2", "judge_label"]:
        m[c] = m[c].map(norm)

    adj_path = D / "human_labels_adjudicator.parquet"
    if adj_path.exists():
        adj = pd.read_parquet(adj_path)[["item_id", "human_label"]].rename(columns={"human_label": "adj"})
        adj["adj"] = adj["adj"].map(norm)
        m = m.merge(adj, on="item_id", how="left")
    else:
        m["adj"] = pd.NA
        print("NOTE: no adjudicator file yet — disagreements will be dropped (agreement-only gold).\n", file=sys.stderr)

    # Adjudicated gold: agreed label if a1==a2, else adjudicator label.
    def gold_of(r):
        if r["a1"] == r["a2"]:
            return r["a1"]
        return r["adj"] if pd.notna(r["adj"]) else None
    m["gold"] = m.apply(gold_of, axis=1)
    missing = int(m["gold"].isna().sum())
    if missing:
        print(f"{missing} disagreement items not yet adjudicated (excluded). Run adjudication to include them.\n")
    scored = m[m["gold"].notna()]

    print("Gold = adjudicated human label (agreement label, or 3rd-annotator blind re-label on disagreements).\n")
    for det, g in scored.groupby("detector"):
        gold = g["gold"].tolist(); j = g["judge_label"].tolist()
        n_dis = int((g["a1"] != g["a2"]).sum())
        acc = sum(a == b for a, b in zip(gold, j)) / len(g)
        p, r, f, bk, tp, fp, fn, tn = prf_bk(gold, j, {norm(x) for x in FAIL[det]})
        iak = kappa(g["a1"].tolist(), g["a2"].tolist())
        print(f"[{det}]  n={len(g)}  ({n_dis} adjudicated)")
        print(f"   inter-annotator kappa (4-way)        = {iak:.2f}")
        print(f"   detector vs adjudicated gold: agreement={acc*100:.0f}%  4-way kappa={kappa(gold,j):.2f}")
        print(f"   failure class {sorted({norm(x) for x in FAIL[det]})}:")
        print(f"      precision={p*100:.1f}%  recall={r*100:.1f}%  F1={f*100:.1f}%  binary-kappa={bk:.2f}  (TP={tp} FP={fp} FN={fn} TN={tn})\n")


if __name__ == "__main__":
    main()
