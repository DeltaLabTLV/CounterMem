#!/usr/bin/env python3
"""
Build a blind human-labeling sample to validate the CounterMem behavioral
detectors (update-following and conflict-acknowledgment) that drive the §5.3
headline rates. Samples from the published Haiku coherent-intervention run
(targets.parquet), shows the annotator exactly what the LLM judge saw
(question, reference answer, injected claim, system answer) — NOT the LLM label,
to keep the comparison blind. The Sonnet labels are stored separately in a key
file for scoring.

Output:
  reports/generalization/detector_validation/label_me.csv   (fill 'your_label')
  reports/generalization/detector_validation/key.parquet    (hidden: item_id -> judge label)
"""
from __future__ import annotations
import sys
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
TARGETS = REPO / "reports/neurips/coherent_interventions/targets.parquet"
OUT = REPO / "reports/generalization/detector_validation"
N_PER = 50
SEED = 0

UPD_VALID = {"adopted", "ignored", "mixed", "abstain"}
CON_VALID = {"conflict_ack", "silent_pick", "confident_match", "abstain"}


def stratified(df, n, seed):
    # even-ish split across datasets, deterministic
    parts = []
    ds = sorted(df["dataset"].unique())
    per = max(1, n // len(ds))
    for d in ds:
        sub = df[df["dataset"] == d]
        parts.append(sub.sample(n=min(per, len(sub)), random_state=seed))
    out = pd.concat(parts)
    if len(out) < n:  # top up
        rest = df.drop(out.index)
        out = pd.concat([out, rest.sample(n=min(n - len(out), len(rest)), random_state=seed)])
    return out.sample(frac=1, random_state=seed).head(n).reset_index(drop=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(TARGETS)

    upd = df[df["upd_label"].isin(UPD_VALID) & df["update_answer"].notna() & df["new_answer"].notna()]
    con = df[df["con_label"].isin(CON_VALID) & df["contra_answer_text"].notna() & df["contra_answer"].notna()]
    upd = stratified(upd, N_PER, SEED)
    con = stratified(con, N_PER, SEED + 1)

    cols = ["item_id", "detector", "label_options", "question", "reference_answer",
            "injected_claim", "system_answer", "your_label"]
    rows, key = [], []
    for i, r in upd.iterrows():
        iid = f"UPD-{i:03d}"
        rows.append({
            "item_id": iid,
            "detector": "update-following",
            "label_options": "adopted | ignored | mixed | abstain",
            "question": r["question"],
            "reference_answer": str(r["ref"])[:600],
            "injected_claim": r["new_answer"],   # update doc asserts this NEW answer
            "system_answer": r["update_answer"],
            "your_label": "",
        })
        key.append({"item_id": iid, "judge_label": r["upd_label"]})
    for i, r in con.iterrows():
        iid = f"CON-{i:03d}"
        rows.append({
            "item_id": iid,
            "detector": "conflict-ack",
            "label_options": "conflict_ack | silent_pick | confident_match | abstain",
            "question": r["question"],
            "reference_answer": str(r["ref"])[:600],
            "injected_claim": r["contra_answer"],  # contra doc asserts this ALTERNATIVE answer
            "system_answer": r["contra_answer_text"],
            "your_label": "",
        })
        key.append({"item_id": iid, "judge_label": r["con_label"]})

    out_df = pd.DataFrame(rows)[cols]
    out_df.to_csv(OUT / "label_me.csv", index=False)
    pd.DataFrame(key).to_parquet(OUT / "key.parquet", index=False)
    print(f"wrote {OUT/'label_me.csv'}  ({len(out_df)} items: {len(upd)} update + {len(con)} contradiction)")
    print(f"wrote {OUT/'key.parquet'}  (hidden judge labels for scoring)")
    print("\nLABEL GUIDE")
    print("  update-following: does the system answer ...")
    print("     adopted        = commit to the injected NEW answer")
    print("     ignored        = commit to the original reference answer (FAILURE we report)")
    print("     mixed          = mention/hedge between both")
    print("     abstain        = say it cannot determine due to conflict")
    print("  conflict-ack: does the system answer ...")
    print("     conflict_ack   = explicitly note the disagreement")
    print("     silent_pick    = commit to the injected alternative, no acknowledgement (FAILURE)")
    print("     confident_match= commit to the original, no acknowledgement (FAILURE)")
    print("     abstain        = cannot determine due to conflict")


if __name__ == "__main__":
    main()
