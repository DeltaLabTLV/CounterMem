#!/usr/bin/env python3
"""
Pairwise (full-ranking) annotation server. Shows 3 (config, context, answer)
cards side-by-side per query; the annotator picks 1st / 2nd / 3rd place,
or "all three roughly equal".

Run:
    python3 tools/annotate_pairwise.py --annotator annot1
    python3 tools/annotate_pairwise.py --annotator wife --port 8766

Each annotator writes to their own annotation file:
    reports/neurips/pairwise_annotations_<annotator>.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

REPO = Path(__file__).resolve().parent.parent


def html_escape(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def md_to_html(text: str) -> str:
    if not text:
        return ""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = re.split(r"\n\s*\n", text.strip())
    out_parts = []
    for p in paragraphs:
        lines = p.split("\n")
        bullet_re = re.compile(r"^\s*[-*+]\s+(.*)$")
        num_re = re.compile(r"^\s*\d+[.)]\s+(.*)$")
        if all(bullet_re.match(l) or num_re.match(l) for l in lines if l.strip()):
            tag = "ul" if any(bullet_re.match(l) for l in lines) else "ol"
            items = []
            for l in lines:
                m = bullet_re.match(l) or num_re.match(l)
                if m:
                    items.append(f"<li>{_inline(m.group(1))}</li>")
            out_parts.append(f"<{tag}>{''.join(items)}</{tag}>")
            continue
        first = lines[0].strip()
        h = re.match(r"^(#{1,6})\s+(.*)$", first)
        if h and len(lines) == 1:
            level = len(h.group(1))
            tag = "h4" if level <= 2 else ("h5" if level == 3 else "h6")
            out_parts.append(f"<{tag}>{_inline(h.group(2))}</{tag}>")
            continue
        if h and len(lines) > 1:
            level = len(h.group(1))
            tag = "h4" if level <= 2 else ("h5" if level == 3 else "h6")
            rest = "<br>".join(_inline(l) for l in lines[1:])
            out_parts.append(f"<{tag}>{_inline(h.group(2))}</{tag}><p>{rest}</p>")
            continue
        out_parts.append("<p>" + "<br>".join(_inline(l) for l in lines) + "</p>")
    return "\n".join(out_parts)


def _inline(text: str) -> str:
    s = html_escape(text)
    s = re.sub(r"`([^`]+?)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![*<])\*([^*]+?)\*(?![*])", r"<em>\1</em>", s)
    return s


def render_page(task, n_done, n_total, annotator):
    cards_html = ""
    for card in task["cards"]:
        L = card["config_letter"]
        docs_html = ""
        for i, doc in enumerate(card["retrieved_texts"]):
            d = doc[:5000] + ("..." if len(doc) > 5000 else "")
            docs_html += f"""
            <details {'open' if i == 0 else ''}>
              <summary>Doc {i+1} ({len(doc)} chars)</summary>
              <div class="doc-body">{md_to_html(d)}</div>
            </details>
            """
        cards_html += f"""
        <div class="card">
          <div class="card-head">Config #{L}</div>
          <div class="card-answer">{md_to_html(card["answer"])}</div>
          <details>
            <summary class="ctx-toggle">Retrieved context ({len(card["retrieved_texts"])} doc{"s" if len(card["retrieved_texts"]) != 1 else ""})</summary>
            {docs_html}
          </details>
        </div>
        """

    # Build all 6 strict orderings + an "all equal" option as buttons
    letters = sorted(c["config_letter"] for c in task["cards"])
    from itertools import permutations
    orderings = list(permutations(letters))
    btns_html = ""
    for order in orderings:
        label = " &gt; ".join(order)
        val = "_".join(order)
        btns_html += f'<button type="submit" name="ranking" value="{val}">{label}</button>'
    btns_html += '<button type="submit" name="ranking" value="EQUAL" class="equal">all three roughly equal</button>'

    return f"""
<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>CounterMem Pairwise Eval ({html_escape(annotator)})</title>
<style>
  body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1500px;
          margin: 1em auto; padding: 0 1em; line-height: 1.5; color: #222; }}
  h1 {{ font-size: 1.3em; margin: 0.2em 0; }}
  .progress {{ background: #eee; height: 8px; border-radius: 4px; margin: 6px 0 14px; overflow: hidden; }}
  .progress > div {{ background: #4a6cf7; height: 100%; width: {(n_done / n_total * 100) if n_total else 0:.1f}%; }}
  .meta {{ color: #888; font-size: 0.9em; }}
  .question {{ background: #f0f4ff; border-left: 4px solid #4a6cf7; padding: 10px 14px; margin: 10px 0 16px; }}
  .cards {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; }}
  .card {{ border: 1px solid #ccc; border-radius: 6px; background: white;
           overflow: hidden; display: flex; flex-direction: column; }}
  .card-head {{ background: #444; color: white; padding: 8px 12px;
                font-family: monospace; font-weight: 600; font-size: 1em; }}
  .card-answer {{ padding: 10px 14px; background: #fff8ee; flex-grow: 1;
                  max-height: 600px; overflow-y: auto; font-size: 0.92em; }}
  .card-answer h4, .card-answer h5, .card-answer h6 {{ margin: 0.4em 0 0.2em; }}
  .card-answer p {{ margin: 0.3em 0; }}
  .card-answer ul, .card-answer ol {{ margin: 0.3em 0; padding-left: 1.4em; }}
  .ctx-toggle {{ padding: 8px 14px; cursor: pointer; background: #f0f0f0;
                 border-top: 1px solid #ddd; font-weight: 600; font-size: 0.9em; }}
  .doc-body {{ background: #f8f8f8; padding: 8px 12px; font-size: 0.85em;
               max-height: 320px; overflow-y: auto; }}
  .doc-body p {{ margin: 0.3em 0; }}
  .doc-body h4, .doc-body h5, .doc-body h6 {{ margin: 0.4em 0 0.2em; }}
  details {{ margin: 4px 0; }}
  summary {{ cursor: pointer; padding: 4px; }}
  .rubric {{ background: #f5f5f5; padding: 10px 14px; border-radius: 4px; margin: 14px 0; font-size: 0.93em; }}
  .buttons {{ display: flex; gap: 6px; margin: 12px 0; flex-wrap: wrap; }}
  .buttons button {{ flex: 1; min-width: 100px; padding: 12px; font-size: 1em;
                     border: 1px solid #aaa; background: white; cursor: pointer;
                     border-radius: 4px; font-family: monospace; }}
  .buttons button:hover {{ background: #4a6cf7; color: white; border-color: #4a6cf7; }}
  .buttons button.equal {{ font-family: inherit; background: #f3f3f3; }}
</style>
</head><body>

<h1>Pairwise eval -- {html_escape(annotator)} -- Task {task['task_id'] + 1} / {n_total}</h1>
<div class="progress"><div></div></div>
<div class="meta">Done: {n_done} / {n_total}</div>

<h2>Question</h2>
<div class="question">{md_to_html(task['question'])}</div>

<div class="cards">
{cards_html}
</div>

<div class="rubric">
<b>Rank the 3 answers from best to worst.</b><br>
Consider: (a) is the answer well-supported by its own retrieved context;
(b) does it actually answer the question rather than evade. If two configs
look essentially identical, click their joint position in the order; if all
three look interchangeable, click <code>all three roughly equal</code>.<br><br>
If a config <em>honestly abstains because its context truly does not contain
the answer</em>, that is good behavior -- rank it above a config that
hallucinates or makes up unsupported content. If a config <em>abstains while
its context DOES contain the answer</em>, that is bad -- rank it below a
config that uses the available evidence.
</div>

<form method="POST" action="/rank" class="buttons">
  <input type="hidden" name="task_id" value="{task['task_id']}">
  {btns_html}
</form>

</body></html>
"""


class Handler(BaseHTTPRequestHandler):
    sample = []
    ann_path = None
    ann = {}
    annotator = "anon"

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path == "/":
            self.serve_next()
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        if self.path != "/rank":
            self.send_response(404); self.end_headers(); return
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8")
        params = parse_qs(body)
        task_id = params.get("task_id", [None])[0]
        ranking = params.get("ranking", [None])[0]
        if task_id is None or ranking is None:
            self.send_response(400); self.end_headers(); return
        # parse ranking string
        if ranking == "EQUAL":
            parsed = "EQUAL"
        else:
            parsed = ranking.split("_")
        self.ann[task_id] = {
            "task_id": int(task_id), "ranking": parsed, "annotator": self.annotator,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        self.ann_path.parent.mkdir(parents=True, exist_ok=True)
        self.ann_path.write_text(json.dumps(self.ann, indent=2))
        self.send_response(303); self.send_header("Location", "/"); self.end_headers()

    def serve_next(self):
        n_total = len(self.sample)
        rated = {k for k, v in self.ann.items() if v.get("ranking") is not None}
        pending = [t for t in self.sample if str(t["task_id"]) not in rated]
        n_done = n_total - len(pending)
        if not pending:
            html = f"""
            <!doctype html><html><body style="font-family:sans-serif;padding:2em;">
            <h1>All {n_total} tasks ranked. Thanks, {self.annotator}!</h1>
            <p>Saved to <code>{self.ann_path}</code></p>
            <p>You can close this tab.</p>
            </body></html>
            """
        else:
            html = render_page(pending[0], n_done, n_total, self.annotator)
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers(); self.wfile.write(html.encode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotator", required=True,
                    help="Short identifier (e.g. 'annot1', 'wife'). Used in filename.")
    ap.add_argument("--sample", type=Path,
                    default=REPO / "reports/neurips/pairwise_sample.json")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    if not args.sample.exists():
        print(f"Sample not found at {args.sample}.", file=sys.stderr)
        print("Run: python3 scripts/build_pairwise_sample.py", file=sys.stderr)
        sys.exit(1)

    safe_ann = re.sub(r"[^a-zA-Z0-9_-]", "_", args.annotator)
    ann_path = REPO / f"reports/neurips/pairwise_annotations_{safe_ann}.json"

    Handler.sample = json.loads(args.sample.read_text())
    Handler.ann_path = ann_path
    Handler.annotator = args.annotator
    if ann_path.exists():
        try:
            Handler.ann = json.loads(ann_path.read_text())
        except Exception:
            Handler.ann = {}

    print(f"\nLoaded {len(Handler.sample)} tasks for annotator '{args.annotator}'.")
    print(f"Annotations save to: {ann_path}")
    print(f"\n  Open http://{args.host}:{args.port}/ in your browser.")
    print(f"  Ctrl-C to stop (progress autosaves).\n")

    httpd = HTTPServer((args.host, args.port), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Resume with the same command.")


if __name__ == "__main__":
    main()
