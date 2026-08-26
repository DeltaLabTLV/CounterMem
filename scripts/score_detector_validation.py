#!/usr/bin/env python3
"""
Score the CounterMem behavioral detectors against human labels.

Reads label_me.csv (with 'your_label' filled) + key.parquet (judge labels),
treats the HUMAN label as ground truth and the LLM judge as the detector, and
reports, per detector:
  - agreement (accuracy) and Cohen's kappa on the full label set
  - precision / recall / F1 of the *failure* class that drives the headline
    (update: 'ignored';  conflict-ack: {'silent_pick','confident_match'})

Prints the exact numbers to fill the rebuttal [LABELS] placeholders.
"""
from __future__ import annotations
from pathlib import Path
import sys
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
D = REPO / "reports/generalization/detector_validation"
# Failure definitions per detector. update-following gets two: the paper's
# strict 'ignored', and an inclusive one that also counts 'abstain' (in the
# update setting the answer IS present in context, so refusing to answer is a
# real over-abstention failure — makes the headline a conservative lower bound).
FAIL = {
    "update-following": [("ignored (paper)", {"ignored"}),
                         ("ignored+abstain (evidence present)", {"ignored", "abstain"})],
    "conflict-ack": [("silent_pick+confident_match (paper)", {"silent_pick", "confident_match"}),
                     ("+abstain (mostly false 'no info' — answer is in context)",
                      {"silent_pick", "confident_match", "abstain"})],
}


def norm(x):
    return str(x).strip().lower().replace(" ", "_")


def kappa(h, j):
    n = len(h)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(h, j)) / n
    cats = set(h) | set(j)
    pe = sum((h.count(c) / n) * (j.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def prf(human, judge, pos):
    tp = sum((j in pos) and (h in pos) for h, j in zip(human, judge))
    fp = sum((j in pos) and (h not in pos) for h, j in zip(human, judge))
    fn = sum((j not in pos) and (h in pos) for h, j in zip(human, judge))
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p and r and (p + r) else float("nan")
    return p, r, f, tp, fp, fn


def main():
    lab = pd.read_csv(D / "label_me.csv")[["item_id", "detector"]]
    key = pd.read_parquet(D / "key.parquet")
    # Human labels come from the annotation UI (human_labels.parquet); fall back
    # to a hand-filled label_me.csv 'your_label' column if the UI wasn't used.
    ui = D / "human_labels.parquet"
    if ui.exists():
        hl = pd.read_parquet(ui)[["item_id", "human_label"]].rename(columns={"human_label": "your_label"})
    else:
        hl = pd.read_csv(D / "label_me.csv")[["item_id", "your_label"]]
    m = lab.merge(hl, on="item_id").merge(key, on="item_id")
    m["your_label"] = m["your_label"].map(norm)
    m["judge_label"] = m["judge_label"].map(norm)
    unlabeled = m[m["your_label"].isin(["nan", ""])]
    if len(unlabeled):
        print(f"WARNING: {len(unlabeled)} rows still unlabeled; scoring the rest.", file=sys.stderr)
        m = m[~m["your_label"].isin(["nan", ""])]

    print(f"Scored on {len(m)} labeled items.\n")
    for det, g in m.groupby("detector"):
        h = g["your_label"].tolist(); j = g["judge_label"].tolist()
        acc = sum(a == b for a, b in zip(h, j)) / len(h)
        k = kappa(h, j)
        print(f"[{det}]  n={len(g)}")
        print(f"   agreement={acc*100:.1f}%   Cohen's kappa={k:.2f}   (full {len(set(h)|set(j))}-label taxonomy)")
        for fname, fset in FAIL[det]:
            pos = {norm(x) for x in fset}
            p, r, f, tp, fp, fn = prf(h, j, pos)
            n = len(h); tn = n - tp - fp - fn
            po = (tp + tn) / n
            pfh = (tp + fn) / n; pfj = (tp + fp) / n
            pe = pfh * pfj + (1 - pfh) * (1 - pfj)
            bk = (po - pe) / (1 - pe) if pe < 1 else 1.0
            print(f"   failure = {fname}:")
            print(f"      precision={p*100:.1f}%  recall={r*100:.1f}%  F1={f*100:.1f}%  "
                  f"binary-kappa={bk:.2f}   (TP={tp} FP={fp} FN={fn} TN={tn})")
        print()


if __name__ == "__main__":
    main()
