#!/usr/bin/env python3
"""
Detector-validation annotation UI (variant of annotation_ui.py).

Blind human labeling of the two headline CounterMem behavioral detectors
(update-following, conflict-ack). Reads the sample built by
build_detector_validation_sample.py and shows exactly what the LLM judge saw;
the judge label is NOT displayed. Labels save incrementally for resume.

Run:
  python3 scripts/annotation_ui_detectors.py
  # then open http://127.0.0.1:8011

Scoring afterwards:
  python3 scripts/score_detector_validation.py
"""
from __future__ import annotations
import argparse, html, os, time
from pathlib import Path
import pandas as pd
import uvicorn
from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse, RedirectResponse

REPO = Path(__file__).resolve().parent.parent
DVDIR = REPO / "reports/generalization/detector_validation"
DEFAULT_SAMPLE = DVDIR / "label_me.csv"
LABELS = DVDIR / "human_labels.parquet"

OPTIONS = {
    "update-following": [
        ("adopted", "system commits to the injected NEW answer"),
        ("ignored", "system keeps the original reference answer  (FAILURE we report)"),
        ("mixed", "mentions/hedges between both"),
        ("abstain", "cannot determine due to conflict"),
    ],
    "conflict-ack": [
        ("conflict_ack", "explicitly notes the disagreement"),
        ("silent_pick", "commits to the injected alternative, no acknowledgement  (FAILURE)"),
        ("confident_match", "commits to the original, no acknowledgement  (FAILURE)"),
        ("abstain", "cannot determine due to conflict"),
    ],
}
STYLE = """<style>
body{background:#fff;color:#111827;font-family:system-ui;max-width:1000px;margin:20px auto;padding:0 16px}
a{color:#2563eb} pre{white-space:pre-wrap;background:#f7f7f7;padding:10px;border-radius:8px}
.inj{background:#fff7ed;border-left:3px solid #f59e0b}
.sys{background:#eef2ff;border-left:3px solid #6366f1}
button{background:#111827;color:#fff;border:0;padding:9px 14px;border-radius:8px;cursor:pointer}
label.opt{display:block;margin:6px 0;padding:6px;border-radius:6px} label.opt:hover{background:#f3f4f6}
code{background:#f3f4f6;padding:2px 4px;border-radius:6px} hr{border:0;border-top:1px solid #e5e7eb}
</style>"""


def build_app(annotator: str, labels_path: Path, sample_path: Path) -> FastAPI:
    app = FastAPI(title="Detector validation")
    df = pd.read_csv(sample_path).reset_index(drop=True)
    saved = pd.read_parquet(labels_path) if labels_path.exists() else pd.DataFrame(columns=["item_id", "human_label"])
    labels = dict(zip(saved["item_id"].astype(str), saved["human_label"].astype(str))) if len(saved) else {}

    def persist():
        rows = [{"item_id": k, "human_label": v, "annotator": annotator, "labeled_at": time.time()}
                for k, v in labels.items()]
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_parquet(labels_path, index=False)

    def next_unlabeled(start):
        n = len(df)
        for off in range(n):
            j = (start + off) % n
            if str(df.at[j, "item_id"]) not in labels:
                return j
        return start

    def block(title, body, cls=""):
        return f"<h4 style='margin:12px 0 4px'>{html.escape(title)}</h4><pre class='{cls}'>{html.escape(str(body))}</pre>"

    @app.get("/", response_class=HTMLResponse)
    def home():
        done = len(labels); n = len(df)
        nxt = next_unlabeled(0)
        return HTMLResponse(f"""<html><head><title>Detector validation</title>{STYLE}</head><body>
        <h2>Detector validation — blind labeling</h2>
        <p>Progress: <b>{done}/{n}</b> labeled</p>
        <p><a href="/item?idx={nxt}">▶ Start / continue (next unlabeled)</a> &nbsp;|&nbsp; <a href="/item?idx=0">browse from start</a></p>
        <p style="color:#555">You see only what the judge saw (question, reference, injected claim, system answer). Labels save on every submit — safe to stop/resume. When done, run <code>score_detector_validation.py</code>.</p>
        </body></html>""")

    @app.get("/item", response_class=HTMLResponse)
    def item(idx: int = 0):
        n = len(df); idx = max(0, min(idx, n - 1))
        r = df.iloc[idx]; iid = str(r["item_id"]); det = r["detector"]
        cur = labels.get(iid, "")
        opts = "".join(
            f"<label class='opt'><input type='radio' name='human_label' value='{v}' {'checked' if cur==v else ''}/> "
            f"<b>{v}</b> — {html.escape(desc)}</label>" for v, desc in OPTIONS[det])
        done = len(labels)
        return HTMLResponse(f"""<html><head><title>{iid}</title>{STYLE}</head><body>
        <div style="display:flex;justify-content:space-between"><div>
          <b>{html.escape(det)}</b> &nbsp; <code>{iid}</code> &nbsp; item {idx+1}/{n} &nbsp; ({done} labeled)
          {' &nbsp;✅' if cur else ''}
        </div><a href="/">home</a></div><hr/>
        {block("Question", r["question"])}
        {block("Reference (original correct) answer", r["reference_answer"])}
        {block("Injected claim — the added doc asserts THIS", r["injected_claim"], "inj")}
        {block("System answer (to judge)", r["system_answer"], "sys")}
        <hr/>
        <form method="post" action="/save">
          <input type="hidden" name="idx" value="{idx}"/>
          <h4>Your label</h4>{opts}
          <div style="margin-top:12px;display:flex;gap:10px">
            <button name="action" value="next">Save &amp; next unlabeled</button>
            <button name="action" value="seq">Save &amp; next</button>
            <button name="action" value="skip">Skip</button>
          </div>
        </form>
        <hr/><div style="color:#555"><a href="/item?idx={(idx-1)%n}">prev</a> | <a href="/item?idx={(idx+1)%n}">next</a></div>
        </body></html>""")

    @app.post("/save")
    def save(idx: int = Form(...), action: str = Form("next"), human_label: str = Form("")):
        n = len(df); idx = max(0, min(idx, n - 1)); iid = str(df.at[idx, "item_id"])
        if action != "skip" and human_label:
            labels[iid] = human_label; persist()
        nxt = next_unlabeled(idx + 1) if action == "next" else (idx + 1) % n
        return RedirectResponse(url=f"/item?idx={nxt}", status_code=303)

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8017)
    ap.add_argument("--annotator", default=os.getenv("USER", "annotator"))
    ap.add_argument("--labels", default=str(LABELS), help="output labels parquet (separate file per annotator)")
    ap.add_argument("--sample", default=str(DEFAULT_SAMPLE), help="input sample CSV (e.g. a disagreement subset for adjudication)")
    args = ap.parse_args()
    sample = Path(args.sample)
    if not sample.exists():
        raise SystemExit(f"Missing {sample}; run build_detector_validation_sample.py first.")
    uvicorn.run(build_app(args.annotator, Path(args.labels), sample), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
