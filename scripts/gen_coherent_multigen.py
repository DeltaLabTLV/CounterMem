#!/usr/bin/env python3
"""
Cross-generator generalization for the coherent-intervention probe.

Regenerates base / update / contradiction answers on the SAME 593 coherent
targets used for the headline Claude-4.5-Haiku result, but with a swappable
generator backend (Ollama/open-weight, or OpenAI). The synthesized payloads
(`update_doc`, `contra_doc`) and the retrieval contexts are reused verbatim
from `reports/neurips/coherent_interventions/targets.parquet`, and the prompts
are imported from `exp_coherent_interventions.py` so that the generator is the
ONLY variable that changes relative to the headline run.

The judge stage is intentionally NOT here: score the produced answers with the
same Sonnet judge (exp_coherent_interventions.py judge stage) or a non-Claude
judge once an API key is available.

Usage:
  # open-weight, no API key (Ollama must be running with the model pulled)
  python3 scripts/gen_coherent_multigen.py --backend ollama --model qwen3:8b

  # OpenAI (needs OPENAI_API_KEY in .env)
  python3 scripts/gen_coherent_multigen.py --backend openai --model gpt-5.4-mini --workers 6

  # smoke test on a few rows
  python3 scripts/gen_coherent_multigen.py --backend ollama --model qwen3:8b --limit 2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
load_dotenv(REPO / ".env")

# Import the EXACT prompts / context formatter used for the headline run so the
# only thing that differs from Claude-4.5-Haiku is the generator backend.
from exp_coherent_interventions import (  # noqa: E402
    GEN_SYSTEM,
    GEN_PROMPT,
    fmt_context,
    TARGETS_PATH,
)

OUT_ROOT = REPO / "reports" / "generalization"
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_think(text: str) -> str:
    """Remove qwen-style <think>...</think> reasoning blocks, keep the answer."""
    return _THINK_RE.sub("", text or "").strip()


# ---------- Backends (single-call, prompt-identical across generators) ----------
def call_ollama(model: str, system: str, user: str, *, base_url: str,
                max_tokens: int, timeout: int) -> str:
    """Ollama native /api/chat with reasoning disabled so the token budget is
    spent on the answer (comparable to the non-thinking Haiku run)."""
    r = requests.post(
        base_url.rstrip("/") + "/api/chat",
        json={
            "model": model,
            "stream": False,
            "think": False,  # ignored by non-reasoning models; disables qwen3 thinking
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": 0, "num_predict": int(max_tokens)},
        },
        timeout=timeout,
    )
    r.raise_for_status()
    return strip_think(r.json().get("message", {}).get("content", ""))


def call_openai(model: str, system: str, user: str, *, base_url: str, api_key: str,
                max_tokens: int, timeout: int) -> str:
    """OpenAI-compatible /v1/chat/completions. Handles the GPT-5.x param renames
    (max_completion_tokens) and temperature restrictions via a graceful retry."""
    url = base_url.rstrip("/") + "/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "content-type": "application/json"}
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    attempts = [
        {"temperature": 0, "max_tokens": int(max_tokens)},
        {"temperature": 0, "max_completion_tokens": int(max_tokens)},  # newer param name
        {"max_completion_tokens": int(max_tokens)},                    # temp not adjustable
    ]
    last = None
    for extra in attempts:
        payload = {"model": model, "messages": messages, **extra}
        r = requests.post(url, headers=headers, json=payload, timeout=timeout)
        if r.status_code < 400:
            return r.json()["choices"][0]["message"]["content"].strip()
        last = f"{r.status_code}: {r.text[:300]}"
        if r.status_code != 400:  # only param errors are worth retrying
            break
    raise RuntimeError(f"openai call failed ({last})")


def make_caller(args):
    if args.backend == "ollama":
        base = args.base_url or os.getenv("RAGOPS_OLLAMA_BASE_URL", "http://localhost:11434")
        return lambda s, u: call_ollama(args.model, s, u, base_url=base,
                                        max_tokens=args.max_tokens, timeout=args.timeout)
    if args.backend == "openai":
        key = os.getenv("OPENAI_API_KEY", "")
        if not key:
            raise SystemExit("OPENAI_API_KEY not set in environment/.env — needed for --backend openai")
        base = args.base_url or "https://api.openai.com"
        return lambda s, u: call_openai(args.model, s, u, base_url=base, api_key=key,
                                        max_tokens=args.max_tokens, timeout=args.timeout)
    raise SystemExit(f"unknown backend {args.backend}")


# ---------- Work list: 593 rows x {base, upd, con} ----------
def build_jobs(df: pd.DataFrame):
    jobs = []
    for i, row in df.iterrows():
        ctx_base = list(row["retrieved_texts"])
        variants = {
            "base": ctx_base,
            "upd": ctx_base + [row["update_doc"]],
            "con": ctx_base + [row["contra_doc"]],
        }
        for kind, ctx in variants.items():
            user = GEN_PROMPT.format(question=row["question"], context=fmt_context(ctx))
            jobs.append((f"gen__{kind}__row{int(i)}", user))
    return jobs


def load_done(results_path: Path):
    done = {}
    if results_path.exists():
        with open(results_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                    if o.get("answer") is not None:
                        done[o["custom_id"]] = o["answer"]
                except Exception:
                    continue
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["ollama", "openai"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", default=None, help="output subdir name (default: sanitized model)")
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--workers", type=int, default=1, help="concurrent requests (1 for local ollama)")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--limit", type=int, default=0, help="only first N targets (smoke test)")
    ap.add_argument("--write-only", action="store_true", help="skip generation, just assemble parquet")
    args = ap.parse_args()

    tag = args.tag or re.sub(r"[^A-Za-z0-9._-]+", "_", f"{args.backend}_{args.model}")
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "gen_results.jsonl"

    df = pd.read_parquet(TARGETS_PATH).dropna(subset=["update_doc", "contra_doc"]).reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)
    jobs = build_jobs(df)
    done = load_done(results_path)
    todo = [(cid, user) for cid, user in jobs if cid not in done]
    print(f"[{tag}] {len(df)} targets, {len(jobs)} generations, {len(done)} cached, {len(todo)} to run",
          file=sys.stderr)

    if not args.write_only and todo:
        caller = make_caller(args)
        lock = threading.Lock()
        n_ok = [len(done)]
        n_err = [0]
        t0 = time.time()

        def run_one(job):
            cid, user = job
            for attempt in range(3):
                try:
                    ans = caller(GEN_SYSTEM, user)
                    return cid, ans, None
                except Exception as e:  # noqa: BLE001
                    err = str(e)[:200]
                    time.sleep(1.5 * (attempt + 1))
            return cid, None, err

        with open(results_path, "a") as fout, ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = [ex.submit(run_one, j) for j in todo]
            for fut in as_completed(futs):
                cid, ans, err = fut.result()
                with lock:
                    fout.write(json.dumps({"custom_id": cid, "answer": ans, "error": err}) + "\n")
                    fout.flush()
                    if ans is not None:
                        n_ok[0] += 1
                    else:
                        n_err[0] += 1
                    tot = n_ok[0] + n_err[0]
                    if tot % 25 == 0 or tot == len(jobs):
                        rate = (n_ok[0] - len(done)) / max(1e-9, time.time() - t0)
                        print(f"[{tag}] {n_ok[0]}/{len(jobs)} ok, {n_err[0]} err, "
                              f"{rate:.2f}/s", file=sys.stderr)

    # ---------- Assemble answers parquet ----------
    # Generated answers use the headline schema's generated-answer column names
    # (base_answer / update_answer / contra_answer_text) so a judge can reuse the
    # exact reference mapping. The REFERENCE strings stay in their own columns:
    # `new_answer` (what the update doc asserts) and `contra_answer` (what the
    # contra doc asserts) — we must NOT overwrite those.
    gen_cols = {"base": "base_answer", "upd": "update_answer", "con": "contra_answer_text"}
    # Drop any stale per-condition labels carried over from the Haiku headline run.
    df = df.drop(columns=[c for c in ("upd_label", "con_label") if c in df.columns])
    done = load_done(results_path)
    for kind, col in gen_cols.items():
        df[col] = [done.get(f"gen__{kind}__row{i}") for i in range(len(df))]
    df["gen_backend"] = args.backend
    df["gen_model"] = args.model
    out_parquet = OUT_ROOT / f"{tag}_answers.parquet"
    df.to_parquet(out_parquet, index=False)
    n_complete = int(df[list(gen_cols.values())].notna().all(axis=1).sum())
    print(f"[{tag}] wrote {out_parquet} ({n_complete}/{len(df)} rows fully generated)", file=sys.stderr)


if __name__ == "__main__":
    main()
