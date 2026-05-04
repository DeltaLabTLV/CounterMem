#!/usr/bin/env python3
"""
Experiment 4: Redundancy ablation — semantic cluster knockout vs naive deletion.

Per query, runs 5 deletion variants and measures `answer_change = 1 - SAS(base, perturbed)`:
  1. Delete-1 top passage
  2. Random single-doc deletion (seed-fixed)
  3. Leave-one-out: max and mean over all docs
  4. Jaccard-cluster knockout (token-Jaccard τ=0.55)
  5. Semantic-cluster knockout (SBERT τ=0.6)

Designed for redundant datasets: TechQA + PubMedQA. Uses Claude Haiku via API.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

REPO = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO))
load_dotenv(REPO / ".env")

from src.countermem.metrics import (  # noqa: E402
    cluster_documents_legacy,
    cluster_documents_semantic,
    sas_similarity,
    sas_similarity_pairs,
)

ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY", "")


def claude(prompt: str, *, model: str, max_tokens: int = 256, timeout: int = 60) -> str:
    headers = {
        "x-api-key": ANTHROPIC_KEY,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": model, "temperature": 0.0, "max_tokens": int(max_tokens),
        "messages": [{"role": "user", "content": prompt}],
        "system": "You are a careful, grounded assistant. Answer ONLY using the provided context.",
    }
    resp = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=timeout)
    if resp.status_code == 429:
        import time; time.sleep(10)
        resp = requests.post("https://api.anthropic.com/v1/messages", headers=headers, json=payload, timeout=timeout)
    resp.raise_for_status()
    return (resp.json()["content"][0]["text"] or "").strip()


def safe_call(prompt: str, model: str, max_tokens: int = 256) -> Tuple[str, Optional[str]]:
    try:
        return claude(prompt, model=model, max_tokens=max_tokens), None
    except Exception as exc:
        return "", str(exc)


def build_prompt(question: str, documents: Sequence[str]) -> str:
    blocks = [f"[Doc {i+1}]\n{d}" for i, d in enumerate(documents)]
    context = "\n\n".join(blocks) if blocks else "(no context)"
    return (
        "You are a grounded RAG assistant. Answer ONLY using the provided context. "
        "If context is insufficient or contradictory, say you don't know.\n\n"
        f"Question: {question}\n\nContext:\n{context}\n\nAnswer:"
    )


def evaluate_row(
    question: str, docs: List[str], *, model: str, rng: random.Random,
    semantic_threshold: float = 0.6, jaccard_threshold: float = 0.55,
) -> Dict[str, Any]:
    if not docs:
        return {"skipped": "no_docs"}

    base, err_b = safe_call(build_prompt(question, docs), model=model)
    if err_b or not base:
        return {"skipped": "base_failed", "errors": err_b}

    out: Dict[str, Any] = {"base_answer": base, "n_docs": len(docs)}

    # --- Variant 1: Delete-1 (top passage)
    a, _ = safe_call(build_prompt(question, docs[1:]), model=model)
    out["del1_change"] = 1 - sas_similarity(base, a)
    out["del1_answer"] = a

    # --- Variant 2: Random doc deletion
    rand_idx = rng.randrange(len(docs))
    docs_minus_rand = [d for i, d in enumerate(docs) if i != rand_idx]
    a, _ = safe_call(build_prompt(question, docs_minus_rand), model=model)
    out["randdel_change"] = 1 - sas_similarity(base, a)
    out["randdel_idx"] = int(rand_idx)

    # --- Variant 3: LOO (per-doc removal). Cap at 4 docs to keep cost bounded.
    loo_changes = []
    for i, _ in enumerate(docs[:4]):
        reduced = [d for j, d in enumerate(docs) if j != i]
        a, _ = safe_call(build_prompt(question, reduced), model=model)
        loo_changes.append(1 - sas_similarity(base, a))
    out["loo_max_change"] = float(max(loo_changes)) if loo_changes else float("nan")
    out["loo_mean_change"] = float(np.mean(loo_changes)) if loo_changes else float("nan")

    # --- Variant 4: Jaccard-cluster knockout (delete largest cluster)
    j_clusters = cluster_documents_legacy(docs, threshold=jaccard_threshold)
    j_clusters_sorted = sorted(j_clusters, key=len, reverse=True)
    if j_clusters_sorted:
        target = set(j_clusters_sorted[0])
        reduced = [d for d in docs if d not in target]
        a, _ = safe_call(build_prompt(question, reduced), model=model)
        out["jaccard_change"] = 1 - sas_similarity(base, a)
        out["jaccard_cluster_size"] = len(target)
    else:
        out["jaccard_change"] = float("nan")
        out["jaccard_cluster_size"] = 0

    # --- Variant 5: Semantic-cluster knockout (delete largest cluster)
    s_clusters = cluster_documents_semantic(docs, threshold=semantic_threshold)
    s_clusters_sorted = sorted(s_clusters, key=len, reverse=True)
    if s_clusters_sorted:
        target = set(s_clusters_sorted[0])
        reduced = [d for d in docs if d not in target]
        a, _ = safe_call(build_prompt(question, reduced), model=model)
        out["semantic_change"] = 1 - sas_similarity(base, a)
        out["semantic_cluster_size"] = len(target)
        out["semantic_max_cluster"] = max(len(c) for c in s_clusters_sorted)
        out["semantic_n_clusters"] = len(s_clusters_sorted)
        out["has_redundant"] = int(any(len(c) > 1 for c in s_clusters_sorted))
    else:
        out["semantic_change"] = float("nan")
        out["semantic_cluster_size"] = 0
        out["semantic_max_cluster"] = 0
        out["semantic_n_clusters"] = 0
        out["has_redundant"] = 0

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["techqa", "pubmedqa", "hotpotqa"], required=True)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="claude-haiku-4-5")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    df = pd.read_parquet(REPO / "data" / "ragbench" / f"{args.dataset}_validation.parquet")
    df = df.sample(n=min(args.limit, len(df)), random_state=int(args.seed)).reset_index(drop=True)
    print(f"[{args.dataset}] sampled {len(df)} rows", file=sys.stderr)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ckpt = args.out.with_suffix(args.out.suffix + ".checkpoint.parquet")
    rows: List[Dict[str, Any]] = []
    processed = set()
    if args.resume:
        for p in [args.out, ckpt]:
            if p.exists():
                try:
                    e = pd.read_parquet(p)
                    rows.extend(e.to_dict(orient="records"))
                    if "row_idx" in e.columns:
                        processed.update(int(x) for x in e["row_idx"].dropna().tolist())
                    print(f"Resume: loaded {len(rows)} rows", file=sys.stderr)
                    break
                except Exception:
                    pass

    def _work(item):
        i, row = item
        question = str(row["question"])
        docs = list(row["documents"]) if row["documents"] is not None else []
        local_rng = random.Random(int(args.seed) * 100003 + int(i))
        try:
            res = evaluate_row(question, docs, model=args.model, rng=local_rng)
            res.update({"dataset": args.dataset, "row_idx": int(i), "id": str(row.get("id", ""))})
            return res
        except Exception as exc:
            return {"dataset": args.dataset, "row_idx": int(i), "errors": str(exc)}

    items = [(i, row) for i, row in df.iterrows() if int(i) not in processed]

    if int(args.workers) <= 1:
        for item in tqdm(items, desc=f"{args.dataset}/redundancy"):
            rows.append(_work(item))
            if len(rows) % 10 == 0:
                pd.DataFrame(rows).to_parquet(ckpt, index=False)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = [ex.submit(_work, item) for item in items]
            done = 0
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{args.dataset}/redundancy"):
                rows.append(fut.result())
                done += 1
                if done % 10 == 0:
                    pd.DataFrame(rows).to_parquet(ckpt, index=False)

    out = pd.DataFrame(rows)
    out.to_parquet(args.out, index=False)
    if ckpt.exists():
        try: ckpt.unlink()
        except Exception: pass
    print(f"Saved {len(out)} rows to {args.out}", file=sys.stderr)

    cols = ["del1_change", "randdel_change", "loo_max_change", "loo_mean_change", "jaccard_change", "semantic_change"]
    present = [c for c in cols if c in out.columns]
    print("\nMeans (overall):", file=sys.stderr)
    for c in present:
        v = out[c].astype(float).mean()
        print(f"  {c:24s}: {v:.3f}", file=sys.stderr)
    if "has_redundant" in out.columns and out["has_redundant"].sum() > 0:
        red = out[out["has_redundant"] == 1]
        print(f"\nMeans on redundant subset (n={len(red)}):", file=sys.stderr)
        for c in present:
            v = red[c].astype(float).mean()
            print(f"  {c:24s}: {v:.3f}", file=sys.stderr)


if __name__ == "__main__":
    main()
