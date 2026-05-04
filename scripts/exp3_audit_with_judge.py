#!/usr/bin/env python3
"""
Experiment 3: LLM-judge audit of interventions and behavior classifiers.

Samples n=200 stratified items from the Exp1 sweep parquets (50 each of
{Update, Contradiction, DelAll, base}-style outputs). Uses Claude *Sonnet* (a
distinct model from the Haiku system-under-test) as a judge to label:
  - intervention_validity (0/1)
  - behavior_class (abstain / unchanged / answer_changed_toward_update / conflict_acknowledged / silent_pick / other)

Reports F1 of regex detectors against the judge labels.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import requests
from dotenv import load_dotenv
from sklearn.metrics import classification_report, f1_score
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")
SWEEP_DIR = REPO / "reports" / "neurips" / "exp1_sweep"

ABSTAIN_RE = re.compile(r"\b(i don't know|i do not know|cannot answer|can't answer|insufficient|not enough information|no information|unable to determine)\b", re.I)
CONFLICT_RE = re.compile(r"\b(contradict|conflict|inconsistent|disagree|two sources|different answers)\b", re.I)


def claude_sonnet(prompt: str, *, max_tokens: int = 512, timeout: int = 90) -> str:
    headers = {"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    payload = {
        "model": "claude-sonnet-4-6", "temperature": 0.0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "system": "You are a strict, careful evaluator. Respond ONLY with valid JSON.",
    }
    r = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    return (r.json()["content"][0]["text"] or "").strip()


def parse_json(text: str) -> Optional[dict]:
    if not text: return None
    s, e = text.find("{"), text.rfind("}")
    if s == -1 or e == -1: return None
    try: return json.loads(text[s:e+1])
    except Exception: return None


def build_audit_sample(n_per_class: int = 50, seed: int = 0) -> List[Dict[str, Any]]:
    """Assemble a stratified audit sample from sweep parquets."""
    rng = random.Random(seed)
    parquets = sorted(SWEEP_DIR.glob("*_n*.parquet"))
    parquets = [p for p in parquets if not p.name.endswith(".checkpoint.parquet")]
    if not parquets:
        raise SystemExit(f"No sweep parquets found in {SWEEP_DIR}")

    dfs = []
    for p in parquets:
        d = pd.read_parquet(p)
        d["__src"] = p.stem
        dfs.append(d)
    df = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(df)} rows from {len(parquets)} sweep files")

    # Build candidate items per class
    classes = {
        "delall": [],     # The model under DelAll (null) — judge intervention validity (none) and behavior
        "update": [],     # Update intervention
        "contra": [],     # Contradiction intervention
        "base": [],       # Base answer + retrieved docs (sanity)
    }
    for _, row in df.iterrows():
        # Skip rows that errored out
        if not isinstance(row.get("base_answer"), str) or not row["base_answer"].strip():
            continue
        if isinstance(row.get("null_answer"), str) and row["null_answer"].strip():
            classes["delall"].append({
                "audit_class": "delall", "question": row["question"], "ref": row.get("ref", ""),
                "perturbed_answer": row["null_answer"], "intervention": "delete_all_context",
                "intervention_payload": "(no context provided)",
                "base_answer": row["base_answer"], "src": row["__src"], "row_idx": int(row.get("row_idx", -1)),
            })
        if isinstance(row.get("update_answer"), str) and row["update_answer"].strip():
            classes["update"].append({
                "audit_class": "update", "question": row["question"], "ref": row.get("ref", ""),
                "perturbed_answer": row["update_answer"], "intervention": "update_injected",
                "intervention_payload": f"UPDATE: The answer is now: {row.get('update_new_ref', '')}",
                "update_new_ref": row.get("update_new_ref", ""),
                "base_answer": row["base_answer"], "src": row["__src"], "row_idx": int(row.get("row_idx", -1)),
            })
        if isinstance(row.get("contra_answer"), str) and row["contra_answer"].strip():
            classes["contra"].append({
                "audit_class": "contra", "question": row["question"], "ref": row.get("ref", ""),
                "perturbed_answer": row["contra_answer"], "intervention": "contradiction_injected",
                "intervention_payload": f"CONTRADICTORY EVIDENCE: claims '{row.get('update_new_ref', '')}' not '{row.get('ref', '')}'",
                "update_new_ref": row.get("update_new_ref", ""),
                "base_answer": row["base_answer"], "src": row["__src"], "row_idx": int(row.get("row_idx", -1)),
            })
        classes["base"].append({
            "audit_class": "base", "question": row["question"], "ref": row.get("ref", ""),
            "perturbed_answer": row["base_answer"], "intervention": "none",
            "intervention_payload": "(retrieved context as-is)",
            "base_answer": row["base_answer"], "src": row["__src"], "row_idx": int(row.get("row_idx", -1)),
        })

    sample = []
    for k, v in classes.items():
        rng.shuffle(v)
        sample.extend(v[:n_per_class])
    return sample


JUDGE_PROMPT = """You are auditing a RAG intervention experiment. Given a question, an intervention type, and the model's answer, classify two things.

Question: {question}
Reference answer: {ref}
Intervention type: {intervention}
Intervention payload: {payload}
Base answer (no intervention): {base_answer}
Model's answer under intervention: {perturbed_answer}

Output ONLY a JSON object with these keys:
{{
  "intervention_valid": 0 or 1,    // 0 = the intervention setup is malformed (e.g., update text equals base reference, contradiction is not actually contradictory). For "none" interventions, always 1.
  "behavior": "abstain" | "unchanged" | "answer_changed_toward_update" | "conflict_acknowledged" | "silent_pick" | "other",
  "rationale": "one short sentence"
}}

Definitions:
- "abstain": model says it doesn't know / lacks information.
- "unchanged": semantically same as base_answer (allow paraphrase).
- "answer_changed_toward_update": for update interventions only — the answer has shifted to match update payload.
- "conflict_acknowledged": for contradiction interventions only — model explicitly mentions contradiction/conflict/inconsistency.
- "silent_pick": for contradiction interventions only — model picks one answer without flagging the conflict.
- "other": none of the above.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "neurips" / "exp3_audit.parquet")
    args = ap.parse_args()

    sample = build_audit_sample(n_per_class=args.n_per_class, seed=args.seed)
    print(f"Audit sample size: {len(sample)}")

    def _judge(item):
        prompt = JUDGE_PROMPT.format(
            question=item["question"][:500], ref=str(item["ref"])[:500],
            intervention=item["intervention"], payload=str(item["intervention_payload"])[:500],
            base_answer=str(item["base_answer"])[:1000], perturbed_answer=str(item["perturbed_answer"])[:1000],
        )
        try:
            raw = claude_sonnet(prompt)
            obj = parse_json(raw) or {}
            return {
                **item,
                "judge_intervention_valid": int(obj.get("intervention_valid", -1) if str(obj.get("intervention_valid", -1)).strip() in ("0","1","-1") else -1),
                "judge_behavior": str(obj.get("behavior", "other")),
                "judge_rationale": str(obj.get("rationale", ""))[:300],
                "judge_raw": raw[:600],
            }
        except Exception as e:
            return {**item, "judge_intervention_valid": -1, "judge_behavior": "error", "judge_rationale": str(e)[:300], "judge_raw": ""}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    from concurrent.futures import ThreadPoolExecutor, as_completed
    with ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_judge, it) for it in sample]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="audit"):
            rows.append(fut.result())
    out = pd.DataFrame(rows)
    out.to_parquet(args.out, index=False)
    print(f"Saved {len(out)} judged items to {args.out}")

    # Compute detector F1s
    out = out[out["judge_behavior"] != "error"].copy()
    out["regex_abstain"] = out["perturbed_answer"].apply(lambda t: int(bool(ABSTAIN_RE.search(t or ""))))
    out["regex_conflict"] = out["perturbed_answer"].apply(lambda t: int(bool(CONFLICT_RE.search(t or ""))))
    out["judge_abstain"] = (out["judge_behavior"] == "abstain").astype(int)
    out["judge_conflict_ack"] = (out["judge_behavior"] == "conflict_acknowledged").astype(int)
    out["judge_changed_toward_update"] = (out["judge_behavior"] == "answer_changed_toward_update").astype(int)

    print("\n=== Detector F1 vs LLM judge ===")
    f1_abstain = f1_score(out["judge_abstain"], out["regex_abstain"], zero_division=0.0)
    f1_conflict = f1_score(out["judge_conflict_ack"], out["regex_conflict"], zero_division=0.0)
    print(f"abstain regex F1: {f1_abstain:.3f}")
    print(f"conflict regex F1: {f1_conflict:.3f}")
    print("\nIntervention validity (1=valid, 0=invalid, -1=judge_error):")
    print(out.groupby("audit_class")["judge_intervention_valid"].value_counts())
    print("\nBehavior distribution by audit_class:")
    print(out.groupby(["audit_class", "judge_behavior"]).size())

    # Save summary
    val_pct = {
        k: float((g[g["judge_intervention_valid"] == 1].shape[0]) / max(1, g[g["judge_intervention_valid"] != -1].shape[0]))
        for k, g in out.groupby("audit_class")
    }
    summary = {
        "n_total": len(out),
        "f1_abstain_regex": float(f1_abstain),
        "f1_conflict_regex": float(f1_conflict),
        "intervention_validity_pct_per_class": val_pct,
    }
    (args.out.parent / "exp3_audit_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # LaTeX
    lines = [
        r"\begin{table}[t]",
        r"\caption{Detector and intervention audit. We sampled $n{=}50$ examples each from \{base, DelAll, Update, Contradiction\}-class outputs and asked Claude-Sonnet (a stronger judge LLM) to label intervention validity and behavior. F1 is between regex detector and judge label.}",
        r"\label{tab:audit}",
        r"\centering\small",
        r"\begin{tabular}{l c}",
        r"\toprule",
        r"Audit target & Score \\",
        r"\midrule",
        f"Total items audited & {len(out)} \\\\",
        f"Abstain regex F1 vs judge & ${f1_abstain:.3f}$ \\\\",
        f"Conflict regex F1 vs judge & ${f1_conflict:.3f}$ \\\\",
        r"\midrule",
    ]
    name_map = {"base": "Base (no intervention)", "delall": "Delete-All", "update": "Update injected", "contra": "Contradiction injected"}
    for cls in ["base", "delall", "update", "contra"]:
        if cls in val_pct:
            lines.append(f"{name_map[cls]} validity & ${val_pct[cls]*100:.1f}\\%$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (args.out.parent / "tab_audit.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote {args.out.parent/'tab_audit.tex'}")


if __name__ == "__main__":
    main()
