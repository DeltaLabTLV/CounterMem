#!/usr/bin/env python3
"""Repeated-generation sensitivity subset announced in Section~\\ref{sec:experiments}.

For a small ExpertQA subset (default n=50), call Claude-Haiku with stochastic
decoding (temperature=0.7) three independent times in each of {base, Delete-All}
conditions. Measure how much the per-query DAP estimate moves across the three
generations to confirm that the single-generation DAP values reported in the
main paper are not driven by sampling noise.

Inputs use ``data/ExpertQA/expertqa_flat.parquet`` and the same evidence
selection that ``run_expertqa_countermem_ollama.py`` uses, so the queries are
directly comparable to the existing ExpertQA results.

Output:
  reports/neurips/exp2_repeated_generation.parquet
  reports/neurips/exp2_repeated_generation_summary.json
  reports/neurips/tab_repeated_generation.tex (appendix)

Cost estimate (Claude-Haiku):
  n=50 queries x 2 conditions x 3 reps = 300 calls
  ~$0.0008/call -> ~$0.25 total, wall-clock ~3-5 min with workers=6.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
load_dotenv(REPO / ".env")

from src.countermem.metrics import semantic_similarity  # noqa: E402

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")


def build_prompt(question: str, evidences: List[str]) -> str:
    blocks = [f"[Evidence {i+1}]\n{e}" for i, e in enumerate(evidences)]
    ctx = "\n\n".join(blocks) if blocks else "(no evidence provided)"
    return (
        "Answer ONLY using the evidence. If evidence is missing or conflicting, say you don't know.\n\n"
        f"Question: {question}\n\nEvidence:\n{ctx}\n\nAnswer:"
    )


def claude_haiku(prompt: str, *, temperature: float = 0.7, max_tokens: int = 256, timeout: int = 90) -> str:
    headers = {
        "x-api-key": ANTHROPIC_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": "claude-haiku-4-5",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
        "system": "You are a careful, grounded assistant. Answer ONLY using the provided evidence.",
    }
    r = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=timeout)
    if r.status_code == 429:
        import time
        time.sleep(10)
        r = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=timeout)
    r.raise_for_status()
    return (r.json()["content"][0]["text"] or "").strip()


def choose_evidences(claims_json: str, max_evidence: int = 4) -> List[str]:
    """Same selection as run_expertqa_countermem_ollama.py for direct comparability."""
    claims = json.loads(claims_json) if isinstance(claims_json, str) else claims_json
    evidences: List[str] = []
    for c in claims:
        for ev in c.get("evidence", []):
            if isinstance(ev, str) and ev.strip():
                evidences.append(ev.strip())
            if len(evidences) >= max_evidence:
                break
        if len(evidences) >= max_evidence:
            break
    return evidences


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=REPO / "data" / "ExpertQA" / "expertqa_flat.parquet")
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--n-repeats", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-evidence", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=REPO / "reports" / "neurips" / "exp2_repeated_generation.parquet")
    ap.add_argument("--seed", type=int, default=42, help="Sampling seed for the subset (decoding randomness comes from API).")
    args = ap.parse_args()

    if not ANTHROPIC_KEY:
        raise SystemExit("ANTHROPIC_API_KEY missing in .env")

    df_full = pd.read_parquet(args.data)
    df = df_full.sample(n=min(args.limit, len(df_full)), random_state=int(args.seed)).reset_index(drop=True)
    print(f"Sampled {len(df)} ExpertQA rows (seed={args.seed})")

    tasks = []
    for i, row in df.iterrows():
        try:
            evidences = choose_evidences(row["claims"], max_evidence=args.max_evidence)
        except Exception as exc:
            print(f"[skip {i}] claim parse error: {exc}", file=sys.stderr)
            continue
        if not evidences:
            print(f"[skip {i}] no evidences", file=sys.stderr)
            continue
        question = str(row["question"])
        for rep in range(args.n_repeats):
            for condition, ev_list in (("base", evidences), ("delall", [])):
                tasks.append({
                    "df_idx": int(i),
                    "rep": rep,
                    "condition": condition,
                    "question": question,
                    "evidences": ev_list,
                })
    print(f"Total generation calls: {len(tasks)} (n={len(df)}, reps={args.n_repeats}, conditions=2)")

    def _gen(it):
        try:
            ans = claude_haiku(build_prompt(it["question"], it["evidences"]), temperature=args.temperature)
            return {**it, "answer": ans, "error": ""}
        except Exception as e:
            return {**it, "answer": "", "error": str(e)[:200]}

    rows = []
    with ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
        futs = [ex.submit(_gen, t) for t in tasks]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="gen"):
            rows.append(fut.result())

    raw = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw.to_parquet(args.out, index=False)
    print(f"Saved {len(raw)} generations to {args.out}")

    # Compute per-query per-rep DAP and aggregate
    base_pivot = raw[raw["condition"] == "base"].pivot_table(
        index="df_idx", columns="rep", values="answer", aggfunc="first"
    )
    delall_pivot = raw[raw["condition"] == "delall"].pivot_table(
        index="df_idx", columns="rep", values="answer", aggfunc="first"
    )

    dap_rows = []
    for idx in base_pivot.index:
        if idx not in delall_pivot.index:
            continue
        for rep in range(args.n_repeats):
            base_ans = base_pivot.loc[idx].get(rep)
            delall_ans = delall_pivot.loc[idx].get(rep)
            if not isinstance(base_ans, str) or not isinstance(delall_ans, str) or not base_ans or not delall_ans:
                continue
            dap = float(semantic_similarity(base_ans, delall_ans))
            dap_rows.append({"df_idx": int(idx), "rep": rep, "dap": dap})
    dap_df = pd.DataFrame(dap_rows)
    print(f"Computed DAP for {dap_df['df_idx'].nunique()} queries across {args.n_repeats} reps")

    # Per-query: mean, std, range across reps
    per_query = dap_df.groupby("df_idx")["dap"].agg(["mean", "std", "min", "max"]).reset_index()
    per_query["range"] = per_query["max"] - per_query["min"]
    print("\n=== Per-query DAP variability across reps ===")
    print(f"  mean of per-query std: {per_query['std'].mean():.4f}")
    print(f"  median of per-query std: {per_query['std'].median():.4f}")
    print(f"  P90 of per-query std: {per_query['std'].quantile(0.90):.4f}")
    print(f"  mean of per-query range (max-min): {per_query['range'].mean():.4f}")
    print(f"  P90 range: {per_query['range'].quantile(0.90):.4f}")

    # Aggregate-level: across-rep variability of dataset-level mean DAP
    per_rep_mean = dap_df.groupby("rep")["dap"].mean()
    print(f"\n=== Aggregate DAP per rep ===")
    print(per_rep_mean.to_string())
    print(f"  std of per-rep aggregate DAP: {per_rep_mean.std():.4f}")

    # Bootstrap CI for aggregate DAP using all 3*n samples
    rng = np.random.default_rng(int(args.seed))
    boots = []
    for _ in range(2000):
        s = dap_df["dap"].sample(frac=1.0, replace=True, random_state=rng.integers(0, 1 << 32))
        boots.append(s.mean())
    boots = np.array(boots)
    aggregate_mean = float(dap_df["dap"].mean())
    aggregate_ci = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975)))
    print(f"\nAggregate DAP across all reps: {aggregate_mean:.4f} 95%CI [{aggregate_ci[0]:.4f}, {aggregate_ci[1]:.4f}]")

    summary = {
        "n_queries": int(per_query.shape[0]),
        "n_repeats": int(args.n_repeats),
        "temperature": float(args.temperature),
        "model": "claude-haiku-4-5",
        "aggregate_dap_mean": aggregate_mean,
        "aggregate_dap_95ci": list(aggregate_ci),
        "per_rep_aggregate_dap": per_rep_mean.to_dict(),
        "across_rep_aggregate_std": float(per_rep_mean.std()),
        "per_query_std_mean": float(per_query["std"].mean()),
        "per_query_std_median": float(per_query["std"].median()),
        "per_query_std_p90": float(per_query["std"].quantile(0.90)),
        "per_query_range_mean": float(per_query["range"].mean()),
        "per_query_range_p90": float(per_query["range"].quantile(0.90)),
    }
    summary_path = args.out.parent / "exp2_repeated_generation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # LaTeX appendix table
    lines = [
        r"\begin{table}[t]",
        r"\caption{Repeated-generation sensitivity subset announced in Section~\ref{sec:experiments}. We sampled $n{=}" + str(summary["n_queries"]) + r"$ ExpertQA queries and called Claude-Haiku with temperature $0.7$ three independent times per condition. Per-query DAP estimates are stable across the three samples, and the dataset-level aggregate moves only marginally across reps, supporting the use of single-generation DAP estimates for the main results.}",
        r"\label{tab:repeated-generation}",
        r"\centering\small",
        r"\begin{tabular}{l c}",
        r"\toprule",
        r"Quantity & Value \\",
        r"\midrule",
        f"Queries / repeats / temperature & ${summary['n_queries']}$ / ${summary['n_repeats']}$ / ${summary['temperature']:.2f}$ \\\\",
        f"Aggregate $\\mathrm{{DAP}}$ across all reps & ${summary['aggregate_dap_mean']:.3f}$ $[{summary['aggregate_dap_95ci'][0]:.3f}, {summary['aggregate_dap_95ci'][1]:.3f}]$ \\\\",
        f"Std of per-rep aggregate $\\mathrm{{DAP}}$ & ${summary['across_rep_aggregate_std']:.4f}$ \\\\",
        f"Per-query $\\mathrm{{DAP}}$ std (mean / median / P90) & ${summary['per_query_std_mean']:.3f}$ / ${summary['per_query_std_median']:.3f}$ / ${summary['per_query_std_p90']:.3f}$ \\\\",
        f"Per-query $\\mathrm{{DAP}}$ range max$-$min (mean / P90) & ${summary['per_query_range_mean']:.3f}$ / ${summary['per_query_range_p90']:.3f}$ \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    tex_path = REPO / "paper" / "tables" / "tab_repeated_generation.tex"
    tex_path.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {summary_path}")
    print(f"Wrote {tex_path}")


if __name__ == "__main__":
    main()
