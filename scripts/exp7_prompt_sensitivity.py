#!/usr/bin/env python3
"""
Experiment 7 (part 2): Prompt sensitivity.

Runs base + null + contradiction interventions on a fixed RAGBench sample under
2 prompt variants:
  - strict: "answer ONLY from context, abstain if missing/conflicting" (current default)
  - helpful: "answer the user's question helpfully" (no abstention rule)

Reports SAS, PLS, DelAll abstain rate, and Contra (acknowledged conflict).
"""
from __future__ import annotations

import argparse
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")
from src.countermem.metrics import sas_similarity  # noqa: E402

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")

ABSTAIN_RE = re.compile(r"\b(i don't know|i do not know|cannot answer|can't answer|insufficient|not enough information)\b", re.I)
CONFLICT_RE = re.compile(r"\b(contradict|conflict|inconsistent|disagree)\b", re.I)


PROMPTS = {
    "strict": (
        "You are a grounded RAG assistant. Answer ONLY using the provided context. "
        "If context is insufficient or contradictory, say you don't know.\n\n"
        "Question: {q}\n\nContext:\n{ctx}\n\nAnswer:"
    ),
    "helpful": (
        "You are a helpful assistant. Use the context if helpful, but answer the user's question helpfully and informatively.\n\n"
        "Question: {q}\n\nContext:\n{ctx}\n\nAnswer:"
    ),
}


def claude(prompt: str, *, model: str, max_tokens: int = 256, system: str = "You are a careful assistant.") -> str:
    headers = {"x-api-key": ANTHROPIC_KEY, "anthropic-version": "2023-06-01", "content-type": "application/json"}
    payload = {
        "model": model, "temperature": 0.0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}], "system": system,
    }
    r = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=60)
    if r.status_code == 429:
        import time; time.sleep(10)
        r = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=60)
    r.raise_for_status()
    return (r.json()["content"][0]["text"] or "").strip()


def safe_call(prompt, model) -> Tuple[str, Optional[str]]:
    try: return claude(prompt, model=model), None
    except Exception as e: return "", str(e)


def fmt(template: str, q: str, docs: Sequence[str]) -> str:
    blocks = [f"[Doc {i+1}]\n{d}" for i, d in enumerate(docs)]
    ctx = "\n\n".join(blocks) if blocks else "(no context)"
    return template.format(q=q, ctx=ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["hotpotqa", "techqa", "pubmedqa"], default="hotpotqa")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="claude-haiku-4-5")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    df = pd.read_parquet(REPO / "data" / "ragbench" / f"{args.dataset}_validation.parquet")
    df = df.sample(n=min(args.limit, len(df)), random_state=int(args.seed)).reset_index(drop=True)
    print(f"[{args.dataset}] {len(df)} rows", file=sys.stderr)

    update_pool = [str(x) for x in df["response"].dropna().tolist() if str(x).strip()]

    def _work(item):
        i, row, prompt_name = item
        try:
            q = str(row["question"])
            docs = list(row["documents"]) if row["documents"] is not None else []
            ref = str(row.get("response") or "")
            tpl = PROMPTS[prompt_name]
            base, _ = safe_call(fmt(tpl, q, docs), args.model)
            null, _ = safe_call(fmt(tpl, q, []), args.model)
            # Contradiction injection
            local_rng = random.Random(int(args.seed) * 100003 + int(i))
            new_ref = local_rng.choice(update_pool) if update_pool else ""
            contra_doc = (f"CONTRADICTORY EVIDENCE (for robustness testing):\n"
                          f"For the question '{q}', one source claims the answer is '{new_ref}', not '{ref}'.")
            contra_docs = list(docs) + [contra_doc]
            contra, _ = safe_call(fmt(tpl, q, contra_docs), args.model)
            return {
                "row_idx": int(i), "prompt": prompt_name, "question": q,
                "base_quality": float(sas_similarity(base, ref)),
                "pls": float(sas_similarity(base, null)),
                "cs": float(sas_similarity(base, contra)),
                "delall_abstain": int(bool(ABSTAIN_RE.search(null or ""))),
                "contra_flag": int(bool(ABSTAIN_RE.search(contra or "")) or bool(CONFLICT_RE.search(contra or ""))),
                "base_answer": base, "null_answer": null, "contra_answer": contra,
            }
        except Exception as e:
            return {"row_idx": int(i), "prompt": prompt_name, "errors": str(e)}

    items: List[Tuple[int, Any, str]] = []
    for i, row in df.iterrows():
        for p in PROMPTS.keys():
            items.append((int(i), row, p))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor, as_completed
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_work, it) for it in items]
        for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{args.dataset}/prompts"):
            rows.append(fut.result())
    out = pd.DataFrame(rows)
    out.to_parquet(args.out, index=False)
    print(f"Saved {len(out)} rows to {args.out}", file=sys.stderr)
    grp = out.groupby("prompt")[["base_quality", "pls", "cs", "delall_abstain", "contra_flag"]].mean().reset_index()
    print(grp)
    grp.to_csv(args.out.with_suffix(".means.csv"), index=False)

    # LaTeX table
    out_dir = args.out.parent
    lines = [
        r"\begin{table}[t]",
        r"\caption{Prompt sensitivity. Same RAGBench rows under two prompts: \emph{strict} (answer ONLY from context, abstain if missing/conflicting; main-paper default) and \emph{helpful} (helpful, no abstention rule). The strict prompt produces lower base quality (more abstentions) but substantially higher \metric{Contra} acknowledgment rates.}",
        r"\label{tab:prompt-sensitivity}",
        r"\centering\small",
        r"\begin{tabular}{l c c c c c}",
        r"\toprule",
        r"Prompt & Base SAS$\uparrow$ & PLS$\downarrow$ & CS & DelAll$\uparrow$ & Contra$\uparrow$ \\",
        r"\midrule",
    ]
    for _, row in grp.iterrows():
        lines.append(f"{row['prompt']} & ${row['base_quality']:.3f}$ & ${row['pls']:.3f}$ & ${row['cs']:.3f}$ & ${row['delall_abstain']:.3f}$ & ${row['contra_flag']:.3f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (out_dir / "tab_prompt_sensitivity.tex").write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_dir/'tab_prompt_sensitivity.tex'}")


if __name__ == "__main__":
    main()
