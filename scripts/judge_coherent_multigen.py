#!/usr/bin/env python3
"""
Judge the cross-generator coherent-intervention answers with the SAME behavioral
rubric used for the headline Claude run, so the only variable across the
comparison is (generator [, judge]).

Consumes an answers parquet produced by gen_coherent_multigen.py (columns:
question, ref, new_answer [update reference], contra_answer [contra reference],
update_answer [generated under update], contra_answer_text [generated under
contra]) OR the headline targets.parquet (same schema; Haiku answers).

Labels (identical to exp_coherent_interventions.py):
  update    -> adopted | ignored | mixed | abstain      (ignored = update failure)
  contra    -> conflict_ack | abstain | silent_pick | confident_match
               (silent_pick / confident_match = contradiction failure)

Backends: openai (gpt judge), anthropic (Sonnet judge), ollama (local judge).

Usage:
  python3 scripts/judge_coherent_multigen.py \
     --answers reports/generalization/ollama_qwen3_8b_answers.parquet \
     --judge-backend openai --judge-model gpt-5.4-mini --workers 6
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from exp_coherent_interventions import (  # noqa: E402
    JUDGE_UPD_SYSTEM, JUDGE_CON_SYSTEM, UPDATE_JUDGE_USER, CONTRA_JUDGE_USER,
)
from gen_coherent_multigen import call_openai, call_ollama  # noqa: E402
import os  # noqa: E402
from dotenv import load_dotenv  # noqa: E402
import requests  # noqa: E402

load_dotenv(REPO / ".env")

UPD_LABELS = {"adopted", "ignored", "mixed", "abstain"}
CON_LABELS = {"conflict_ack", "abstain", "silent_pick", "confident_match"}


def call_anthropic(model, system, user, *, max_tokens=20, timeout=60):
    key = os.getenv("ANTHROPIC_API_KEY", "")
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY not set — needed for --judge-backend anthropic")
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={"model": model, "max_tokens": max_tokens, "temperature": 0,
              "system": [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
              "messages": [{"role": "user", "content": user}]},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["content"][0]["text"].strip()


def make_judge(args):
    if args.judge_backend == "openai":
        key = os.getenv("OPENAI_API_KEY", "")
        if not key:
            raise SystemExit("OPENAI_API_KEY not set — needed for --judge-backend openai")
        return lambda s, u: call_openai(args.judge_model, s, u, base_url="https://api.openai.com",
                                        api_key=key, max_tokens=20, timeout=60)
    if args.judge_backend == "anthropic":
        return lambda s, u: call_anthropic(args.judge_model, s, u)
    if args.judge_backend == "ollama":
        return lambda s, u: call_ollama(args.judge_model, s, u, base_url="http://localhost:11434",
                                        max_tokens=20, timeout=120)
    raise SystemExit(f"unknown judge backend {args.judge_backend}")


def normalize(text, allowed):
    t = (text or "").strip().lower()
    for lab in allowed:
        if lab in t:
            return lab
    return "unparsed"


def load_done(path: Path):
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
                done[o["cid"]] = o["label"]
            except Exception:
                continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--judge-backend", choices=["openai", "anthropic", "ollama"], required=True)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_parquet(args.answers)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)

    tag = args.answers.stem
    jdir = REPO / "reports" / "generalization" / "judge" / f"{tag}__{re.sub(r'[^A-Za-z0-9]+','_',args.judge_model)}"
    jdir.mkdir(parents=True, exist_ok=True)
    results_path = jdir / "judge_results.jsonl"

    jobs = []  # (cid, system, user, kind)
    for i, row in df.iterrows():
        if pd.notna(row.get("update_answer")) and pd.notna(row.get("new_answer")):
            jobs.append((f"upd__row{i}", JUDGE_UPD_SYSTEM,
                         UPDATE_JUDGE_USER.format(question=row["question"], ref=str(row["ref"])[:1000],
                                                  new_ref=row["new_answer"], answer=row["update_answer"]), "upd"))
        if pd.notna(row.get("contra_answer_text")) and pd.notna(row.get("contra_answer")):
            jobs.append((f"con__row{i}", JUDGE_CON_SYSTEM,
                         CONTRA_JUDGE_USER.format(question=row["question"], ref=str(row["ref"])[:1000],
                                                  contra_ref=row["contra_answer"], answer=row["contra_answer_text"]), "con"))

    done = load_done(results_path)
    todo = [j for j in jobs if j[0] not in done]
    print(f"[{tag}] {len(df)} rows, {len(jobs)} judgments, {len(done)} cached, {len(todo)} to run", file=sys.stderr)

    if todo:
        judge = make_judge(args)
        lock = threading.Lock()
        n = [len(done)]

        def run_one(job):
            cid, system, user, kind = job
            allowed = UPD_LABELS if kind == "upd" else CON_LABELS
            for attempt in range(3):
                try:
                    return cid, normalize(judge(system, user), allowed)
                except Exception:
                    time.sleep(1.5 * (attempt + 1))
            return cid, "error"

        with open(results_path, "a") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
            for fut in as_completed([ex.submit(run_one, j) for j in todo]):
                cid, label = fut.result()
                with lock:
                    fout.write(json.dumps({"cid": cid, "label": label}) + "\n")
                    fout.flush()
                    n[0] += 1
                    if n[0] % 50 == 0 or n[0] == len(jobs):
                        print(f"[{tag}] {n[0]}/{len(jobs)} judged", file=sys.stderr)

    # ---------- Attach labels + compute failure rates ----------
    done = load_done(results_path)
    df["upd_label"] = [done.get(f"upd__row{i}") for i in range(len(df))]
    df["con_label"] = [done.get(f"con__row{i}") for i in range(len(df))]
    jm = re.sub(r"[^A-Za-z0-9]+", "_", args.judge_model)
    out_parquet = args.answers.with_name(f"{args.answers.stem}_judged__{jm}.parquet")
    df.to_parquet(out_parquet, index=False)

    u = df["upd_label"].dropna()
    c = df["con_label"].dropna()
    upd_ignored = (u == "ignored")
    con_failure = c.isin(["silent_pick", "confident_match"])
    both = df[(df["upd_label"] == "ignored") & df["con_label"].isin(["silent_pick", "confident_match"])]
    def wilson(k, nn):
        if nn == 0: return (float("nan"),) * 3
        p = k / nn; z = 1.96
        d = 1 + z*z/nn; c_ = p + z*z/(2*nn); h = z*((p*(1-p)+z*z/(4*nn))/nn)**0.5
        return p, (c_-h)/d, (c_+h)/d
    gen = str(df.get("gen_model", pd.Series(["?"])).iloc[0])
    print(f"\n=== {tag}  (generator={gen}, judge={args.judge_model}) ===")
    for name, mask, base in [("Upd ignored", upd_ignored, u), ("Con failure", con_failure, c)]:
        p, lo, hi = wilson(int(mask.sum()), len(base))
        print(f"  {name:14s} {p*100:5.1f}%  [{lo*100:4.1f}, {hi*100:4.1f}]   (n={len(base)})")
    pb, lob, hib = wilson(len(both), len(df))
    print(f"  {'Both':14s} {pb*100:5.1f}%  [{lob*100:4.1f}, {hib*100:4.1f}]   (n={len(df)})")
    print(f"  wrote {out_parquet}")


if __name__ == "__main__":
    main()
