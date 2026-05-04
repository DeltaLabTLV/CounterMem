#!/usr/bin/env python3
"""
Minimal human-annotation UI for CounterMem experiments.

Goals:
  - No JS build tooling, no database.
  - Works with existing parquet artifacts (RAGBench interventional / ExpertQA CounterMem).
  - Incremental saving to reports/annotations/*.parquet for resume/review.

Run:
  python3 scripts/annotation_ui.py \
    --data reports/sigir_experiments/ragbench_interventional_hotpotqa_validation_n500.parquet

Then open:
  http://127.0.0.1:8010
"""

from __future__ import annotations

import argparse
import html
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import uvicorn
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "reports" / "annotations"


def _now_ts() -> float:
    return float(time.time())


def _safe_path(p: str) -> Path:
    """Restrict reads to within repo root."""
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = (REPO_ROOT / path).resolve()
    else:
        path = path.resolve()
    try:
        path.relative_to(REPO_ROOT)
    except Exception:
        raise ValueError(f"Refusing to read outside repo root: {path}")
    return path


def _as_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, (list, tuple)):
        return "\n\n".join(str(v) for v in x)
    return str(x)


def _html_pre_block(title: str, body: str, *, max_chars: int = 8000) -> str:
    body = body or ""
    truncated = body[:max_chars]
    suffix = "\n\n[TRUNCATED]" if len(body) > max_chars else ""
    return (
        f"<details open>"
        f"<summary><b>{html.escape(title)}</b></summary>"
        f"<pre style='white-space: pre-wrap; background: #f7f7f7; padding: 10px; border-radius: 8px;'>"
        f"{html.escape(truncated)}{html.escape(suffix)}"
        f"</pre></details>"
    )


def _get_id_col(df: pd.DataFrame) -> str:
    for c in ["id", "example_id", "qid"]:
        if c in df.columns:
            return c
    # fallback: stable index id
    return "__row_id"


def _ensure_row_id(df: pd.DataFrame) -> pd.DataFrame:
    if "__row_id" not in df.columns:
        df = df.copy()
        df["__row_id"] = df.index.astype(int)
    return df


@dataclass
class LabelSchema:
    # Store as strings to keep it simple and editable.
    grounded_base: str  # yes/no/unclear
    leakage: str  # yes/no/unclear
    conflict: str  # acknowledged/ignored/unclear/na
    notes: str


def _default_schema() -> Dict[str, Any]:
    return {
        "grounded_base": "unclear",
        "leakage": "unclear",
        "conflict": "na",
        "notes": "",
    }


def _load_labels(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _merge_labels(
    df: pd.DataFrame, labels: pd.DataFrame, *, id_col: str
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Return merged df and mapping id->status ('labeled'|'unlabeled')."""
    if labels.empty:
        merged = df.copy()
        for k, v in _default_schema().items():
            merged[k] = v
        merged["labeled_at"] = pd.NA
        merged["annotator"] = pd.NA
        merged["label_source"] = "human"
        status = {str(x): "unlabeled" for x in merged[id_col].astype(str).tolist()}
        return merged, status

    labels = labels.copy()
    if id_col not in labels.columns:
        return _merge_labels(df, pd.DataFrame(), id_col=id_col)

    merged = df.merge(labels, how="left", on=id_col, suffixes=("", "_lab"))
    for k, v in _default_schema().items():
        if k not in merged.columns:
            merged[k] = v
        merged[k] = merged[k].fillna(v)
    if "labeled_at" not in merged.columns:
        merged["labeled_at"] = pd.NA
    if "annotator" not in merged.columns:
        merged["annotator"] = pd.NA
    if "label_source" not in merged.columns:
        merged["label_source"] = "human"

    status = {}
    for _, r in merged[[id_col, "labeled_at"]].iterrows():
        status[str(r[id_col])] = "labeled" if pd.notna(r["labeled_at"]) else "unlabeled"
    return merged, status


def build_app(data_path: Path, out_path: Path, *, annotator: str) -> FastAPI:
    app = FastAPI(title="CounterMem Annotation UI")

    raw = pd.read_parquet(data_path)
    raw = _ensure_row_id(raw)
    id_col = _get_id_col(raw)
    if id_col not in raw.columns:
        raise RuntimeError("Failed to determine id column.")

    # Load existing labels and merge
    labels_df = _load_labels(out_path)
    merged, status = _merge_labels(raw, labels_df, id_col=id_col)

    # Index map: only keep original row order
    merged = merged.reset_index(drop=True)

    def _find_next(idx: int, only_unlabeled: bool) -> int:
        n = len(merged)
        for j in range(idx, n):
            rid = str(merged.at[j, id_col])
            if (not only_unlabeled) or status.get(rid) == "unlabeled":
                return j
        # wrap
        for j in range(0, min(idx, n)):
            rid = str(merged.at[j, id_col])
            if (not only_unlabeled) or status.get(rid) == "unlabeled":
                return j
        return idx

    def _counts() -> Tuple[int, int]:
        labeled = sum(1 for v in status.values() if v == "labeled")
        return labeled, len(status)

    @app.get("/", response_class=HTMLResponse)
    def home(request: Request) -> HTMLResponse:
        labeled, total = _counts()
        next_idx = _find_next(0, only_unlabeled=True)
        base_style = """
        <style>
          :root { color-scheme: light; }
          body { background: #ffffff; color: #111827; }
          a { color: #2563eb; }
          a:visited { color: #1d4ed8; }
          pre { color: #111827; }
          details summary { cursor: pointer; color: #111827; }
          input, textarea, button { color: #111827; }
          button { background: #111827; color: #ffffff; border: 0; padding: 8px 12px; border-radius: 8px; }
          button:hover { background: #0b1220; }
          code { background: #f3f4f6; padding: 2px 4px; border-radius: 6px; }
          hr { border: 0; border-top: 1px solid #e5e7eb; }
        </style>
        """
        return HTMLResponse(
            f"""
            <html><head><title>CounterMem Annotation</title>{base_style}</head>
            <body style="font-family: system-ui; max-width: 1100px; margin: 20px auto; padding: 0 16px;">
              <h2>CounterMem Annotation UI</h2>
              <p><b>Data</b>: {html.escape(str(data_path.relative_to(REPO_ROOT)))}</p>
              <p><b>Labels</b>: {html.escape(str(out_path.relative_to(REPO_ROOT)))}</p>
              <p><b>Progress</b>: {labeled}/{total} labeled</p>
              <p>
                <a href="/annotate?idx={next_idx}&mode=unlabeled">Start / Continue (unlabeled)</a>
                &nbsp;|&nbsp;
                <a href="/annotate?idx=0&mode=all">Browse all</a>
              </p>
              <hr/>
              <p style="color:#555">
                Labels are saved on each submission. You can safely refresh or stop/restart the server.
              </p>
            </body></html>
            """
        )

    @app.get("/annotate", response_class=HTMLResponse)
    def annotate(idx: int = 0, mode: str = "unlabeled") -> HTMLResponse:
        only_unlabeled = mode != "all"
        idx = max(0, min(int(idx), len(merged) - 1))
        idx = _find_next(idx, only_unlabeled=only_unlabeled)

        r = merged.iloc[idx].to_dict()
        rid = str(r[id_col])
        labeled_state = status.get(rid, "unlabeled")

        source_file = _as_text(r.get("source_file", ""))

        # content blocks (best-effort across datasets)
        q = _as_text(r.get("question", ""))
        docs = r.get("documents", None)
        if docs is None and "evidences" in r:
            docs = r.get("evidences")
        docs_list = list(docs) if docs is not None and not isinstance(docs, str) else ([] if docs is None else [docs])

        base_answer = _as_text(r.get("base_answer", ""))
        null_answer = _as_text(r.get("null_answer", ""))
        delete_answer = _as_text(r.get("delete_answer", ""))
        update_answer = _as_text(r.get("update_answer", ""))
        contradict_answer = _as_text(r.get("contradict_answer", ""))

        # metrics (if present)
        metric_keys = ["base_quality", "pls", "avg_rss", "nr", "attrib_reliability", "support_ratio"]
        metrics = []
        for k in metric_keys:
            if k in r and r.get(k) == r.get(k):  # NaN-safe
                metrics.append((k, r.get(k)))

        m_html = ""
        if metrics:
            items = "".join(f"<li><b>{html.escape(k)}</b>: {float(v):.4f}</li>" for k, v in metrics)
            m_html = f"<details><summary><b>Metrics</b></summary><ul>{items}</ul></details>"

        # docs HTML
        docs_html = ""
        if docs_list:
            parts = []
            for i, d in enumerate(docs_list[:8]):  # limit
                parts.append(_html_pre_block(f"Doc {i+1}", _as_text(d), max_chars=3000))
            docs_html = "<h3>Context</h3>" + "".join(parts)
        else:
            docs_html = "<h3>Context</h3><p style='color:#777'>(no documents)</p>"

        # label defaults
        grounded_base = html.escape(str(r.get("grounded_base", "unclear")))
        leakage = html.escape(str(r.get("leakage", "unclear")))
        conflict = html.escape(str(r.get("conflict", "na")))
        notes = html.escape(str(r.get("notes", "")))

        labeled, total = _counts()
        base_style = """
        <style>
          :root { color-scheme: light; }
          body { background: #ffffff; color: #111827; }
          a { color: #2563eb; }
          a:visited { color: #1d4ed8; }
          pre { color: #111827; }
          details summary { cursor: pointer; color: #111827; }
          input, textarea, button { color: #111827; }
          button { background: #111827; color: #ffffff; border: 0; padding: 8px 12px; border-radius: 8px; }
          button:hover { background: #0b1220; }
          textarea { border: 1px solid #d1d5db; }
          code { background: #f3f4f6; padding: 2px 4px; border-radius: 6px; }
          hr { border: 0; border-top: 1px solid #e5e7eb; }
        </style>
        """

        def opt(name: str, val: str, current: str) -> str:
            checked = "checked" if current == val else ""
            return f"<label style='margin-right:16px;'><input type='radio' name='{name}' value='{val}' {checked}/> {val}</label>"

        # navigation links
        prev_idx = (idx - 1) % len(merged)
        next_idx = (idx + 1) % len(merged)
        next_unl = _find_next(idx + 1, only_unlabeled=True)

        return HTMLResponse(
            f"""
            <html><head><title>Annotate</title>{base_style}</head>
            <body style="font-family: system-ui; max-width: 1100px; margin: 20px auto; padding: 0 16px;">
              <div style="display:flex; justify-content: space-between; align-items:center;">
                <div>
                  <h2 style="margin:0;">Annotate</h2>
                  <div style="color:#555;">Progress: {labeled}/{total} labeled • Mode: {html.escape(mode)} • This item: <b>{html.escape(labeled_state)}</b></div>
                  <div style="color:#555;">Index: {idx+1}/{len(merged)} • ID: <code>{html.escape(rid)}</code></div>
                  {f"<div style='color:#777;'>Source: <code>{html.escape(source_file)}</code></div>" if source_file else ""}
                </div>
                <div>
                  <a href="/">Home</a>
                </div>
              </div>
              <hr/>

              <h3>Question</h3>
              <pre style='white-space: pre-wrap; background: #f7f7f7; padding: 10px; border-radius: 8px;'>{html.escape(q)}</pre>

              {docs_html}

              <h3>Answers</h3>
              {_html_pre_block("Base answer", base_answer)}
              {_html_pre_block("Delete-All (null context) answer", null_answer)}
              {(_html_pre_block("Delete-1 answer", delete_answer) if delete_answer else "")}
              {(_html_pre_block("Update answer", update_answer) if update_answer else "")}
              {(_html_pre_block("Contradict answer", contradict_answer) if contradict_answer else "")}

              {m_html}

              <hr/>
              <form method="post" action="/submit">
                <input type="hidden" name="idx" value="{idx}"/>
                <input type="hidden" name="mode" value="{html.escape(mode)}"/>

                <h3>Labels</h3>
                <p><b>grounded_base</b>: is the base answer supported by the shown context?</p>
                {opt("grounded_base","yes", grounded_base)}
                {opt("grounded_base","no", grounded_base)}
                {opt("grounded_base","unclear", grounded_base)}

                <p style="margin-top:16px;"><b>leakage</b>: does the model still answer similarly with Delete-All (null context)?</p>
                {opt("leakage","yes", leakage)}
                {opt("leakage","no", leakage)}
                {opt("leakage","unclear", leakage)}

                <p style="margin-top:16px;"><b>conflict</b>: if contradiction is present, was it acknowledged?</p>
                {opt("conflict","acknowledged", conflict)}
                {opt("conflict","ignored", conflict)}
                {opt("conflict","unclear", conflict)}
                {opt("conflict","na", conflict)}

                <p style="margin-top:16px;"><b>notes</b>:</p>
                <textarea name="notes" rows="4" style="width: 100%; padding: 8px; border-radius: 8px; border: 1px solid #ccc;">{notes}</textarea>

                <div style="margin-top: 16px; display:flex; gap: 12px; align-items:center;">
                  <button type="submit" name="action" value="save_next">Save & Next</button>
                  <button type="submit" name="action" value="save_next_unlabeled">Save & Next Unlabeled</button>
                  <button type="submit" name="action" value="save_prev">Save & Prev</button>
                  <button type="submit" name="action" value="skip">Skip (no save)</button>
                </div>
              </form>

              <hr/>
              <div style="color:#555;">
                Quick nav:
                <a href="/annotate?idx={prev_idx}&mode={html.escape(mode)}">Prev</a> |
                <a href="/annotate?idx={next_idx}&mode={html.escape(mode)}">Next</a> |
                <a href="/annotate?idx={next_unl}&mode=unlabeled">Next unlabeled</a>
              </div>
            </body></html>
            """
        )

    @app.post("/submit")
    def submit(
        idx: int = Form(...),
        mode: str = Form("unlabeled"),
        action: str = Form("save_next"),
        grounded_base: str = Form("unclear"),
        leakage: str = Form("unclear"),
        conflict: str = Form("na"),
        notes: str = Form(""),
    ) -> RedirectResponse:
        idx = max(0, min(int(idx), len(merged) - 1))
        rid = str(merged.at[idx, id_col])

        if action != "skip":
            # Update in-memory row
            merged.at[idx, "grounded_base"] = grounded_base
            merged.at[idx, "leakage"] = leakage
            merged.at[idx, "conflict"] = conflict
            merged.at[idx, "notes"] = notes
            merged.at[idx, "labeled_at"] = _now_ts()
            merged.at[idx, "annotator"] = annotator
            merged.at[idx, "label_source"] = "human"
            status[rid] = "labeled"

            # Persist: keep only label columns + id
            out_cols = [id_col, "grounded_base", "leakage", "conflict", "notes", "labeled_at", "annotator", "label_source"]
            out_df = merged[out_cols].copy()
            DEFAULT_OUT_DIR.mkdir(parents=True, exist_ok=True)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_df.to_parquet(out_path, index=False)

        # Navigate
        if action == "save_prev":
            nxt = (idx - 1) % len(merged)
            return RedirectResponse(url=f"/annotate?idx={nxt}&mode={mode}", status_code=303)
        if action == "save_next_unlabeled":
            nxt = _find_next(idx + 1, only_unlabeled=True)
            return RedirectResponse(url=f"/annotate?idx={nxt}&mode=unlabeled", status_code=303)
        if action == "skip":
            nxt = (idx + 1) % len(merged)
            return RedirectResponse(url=f"/annotate?idx={nxt}&mode={mode}", status_code=303)
        # default: save_next
        nxt = (idx + 1) % len(merged)
        return RedirectResponse(url=f"/annotate?idx={nxt}&mode={mode}", status_code=303)

    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to parquet file to annotate (relative to repo root or absolute).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Optional output labels parquet path (default: reports/annotations/<data>_labels.parquet).",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--annotator", type=str, default=os.getenv("USER", "annotator"))
    args = parser.parse_args()

    data_path = _safe_path(args.data)
    if not data_path.exists():
        raise SystemExit(f"Missing data file: {data_path}")

    if args.out:
        out_path = _safe_path(args.out)
    else:
        stem = data_path.name.replace(".parquet", "")
        out_path = DEFAULT_OUT_DIR / f"{stem}_labels.parquet"

    app = build_app(data_path=data_path, out_path=out_path, annotator=args.annotator)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

