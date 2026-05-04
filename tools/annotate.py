#!/usr/bin/env python3
"""
Self-contained annotation server for the user-conducted human evaluation.
Stdlib only -- no Streamlit, no Flask. Run:

    python3 tools/annotate.py

Then open http://localhost:8765/ in your browser. Ratings autosave to
reports/neurips/human_eval_annotations.json after each click. Close the tab
or hit Ctrl-C to stop; resume by re-running the same command.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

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
    """Minimal Markdown -> HTML for displaying RAG outputs.

    Handles: ATX headings (#..######), **bold**, *italic*, `inline code`,
    bullet lists (- / *), numbered lists (1.), paragraphs (blank-line
    separated), and inline newlines (-> <br>).
    """
    import re

    if not text:
        return ""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")

    # Split into paragraphs by blank lines
    paragraphs = re.split(r"\n\s*\n", text.strip())
    out_parts = []

    for p in paragraphs:
        lines = p.split("\n")
        # Detect bullet/numbered list block (all lines look like list items)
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

        # Heading detection on first line
        first = lines[0].strip()
        h = re.match(r"^(#{1,6})\s+(.*)$", first)
        if h and len(lines) == 1:
            level = len(h.group(1))
            # Map md heading levels into h3..h5 to fit the page (h1/h2 reserved)
            tag = "h3" if level <= 2 else ("h4" if level == 3 else "h5")
            out_parts.append(f"<{tag}>{_inline(h.group(2))}</{tag}>")
            continue
        if h and len(lines) > 1:
            level = len(h.group(1))
            tag = "h3" if level <= 2 else ("h4" if level == 3 else "h5")
            rest = "<br>".join(_inline(l) for l in lines[1:])
            out_parts.append(f"<{tag}>{_inline(h.group(2))}</{tag}><p>{rest}</p>")
            continue

        # Plain paragraph: join lines with <br>
        out_parts.append(
            "<p>" + "<br>".join(_inline(l) for l in lines) + "</p>"
        )

    return "\n".join(out_parts)


def _inline(text: str) -> str:
    """Inline markdown: escape, then re-introduce **bold**, *italic*, `code`."""
    import re

    s = html_escape(text)
    # `code` (do first so its asterisks aren't matched)
    s = re.sub(r"`([^`]+?)`", r"<code>\1</code>", s)
    # **bold**
    s = re.sub(r"\*\*([^*]+?)\*\*", r"<strong>\1</strong>", s)
    # *italic* (avoid matching inside already-emitted tags)
    s = re.sub(r"(?<![*<])\*([^*]+?)\*(?![*])", r"<em>\1</em>", s)
    return s


def render_page(pair, n_done, n_total):
    docs_html = ""
    for i, doc in enumerate(pair["retrieved_texts"]):
        truncated = (doc[:6000] + ("..." if len(doc) > 6000 else ""))
        rendered = md_to_html(truncated)
        docs_html += f"""
        <details {'open' if i == 0 else ''}>
          <summary>Doc {i+1} ({len(doc)} chars)</summary>
          <div class="doc-body">{rendered}</div>
        </details>
        """

    return f"""
<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>CounterMem Human Eval</title>
<style>
  body {{ font-family: -apple-system, system-ui, sans-serif; max-width: 1100px;
          margin: 1.5em auto; padding: 0 1.5em; line-height: 1.5; color: #222; }}
  h1 {{ font-size: 1.4em; margin-bottom: 0.2em; }}
  .progress {{ background: #eee; height: 8px; border-radius: 4px; margin: 6px 0 16px; overflow: hidden; }}
  .progress > div {{ background: #4a6cf7; height: 100%; width: {(n_done / n_total * 100) if n_total else 0:.1f}%; }}
  .question {{ background: #f0f4ff; border-left: 4px solid #4a6cf7; padding: 10px 14px; margin: 10px 0; }}
  .answer {{ background: #fff8ee; border-left: 4px solid #f7a64a; padding: 10px 14px; margin: 10px 0; }}
  details {{ margin: 6px 0; }}
  summary {{ cursor: pointer; font-weight: 600; padding: 4px; }}
  pre {{ font-size: 0.92em; }}
  .doc-body {{ background: #f8f8f8; padding: 10px 14px; border-radius: 4px;
               font-size: 0.93em; line-height: 1.55; max-height: 480px; overflow-y: auto; }}
  .doc-body h3, .doc-body h4, .doc-body h5 {{ margin: 0.6em 0 0.2em; }}
  .doc-body p {{ margin: 0.4em 0; }}
  .doc-body ul, .doc-body ol {{ margin: 0.3em 0; padding-left: 1.6em; }}
  .doc-body code {{ background: #e8e8e8; padding: 1px 4px; border-radius: 3px; font-size: 0.9em; }}
  .answer h3, .answer h4, .answer h5 {{ margin: 0.5em 0 0.2em; }}
  .answer p {{ margin: 0.4em 0; }}
  .answer ul, .answer ol {{ margin: 0.3em 0; padding-left: 1.6em; }}
  .answer code {{ background: #fff1d6; padding: 1px 4px; border-radius: 3px; font-size: 0.9em; }}
  .rubric {{ background: #f5f5f5; padding: 10px 14px; border-radius: 4px; margin: 12px 0; }}
  .rubric code {{ background: #ddd; padding: 0 4px; border-radius: 2px; }}
  .buttons {{ display: flex; gap: 8px; margin: 16px 0; flex-wrap: wrap; }}
  .buttons button {{ flex: 1; min-width: 80px; padding: 14px; font-size: 1.1em;
                     border: 1px solid #aaa; background: white; cursor: pointer;
                     border-radius: 4px; }}
  .buttons button:hover {{ background: #4a6cf7; color: white; border-color: #4a6cf7; }}
  .meta {{ color: #888; font-size: 0.9em; }}
  .config-tag {{ display: inline-block; background: #ddd; padding: 2px 8px; border-radius: 3px; font-family: monospace; }}
</style>
</head><body>

<h1>Pair {pair['pair_id'] + 1} / {n_total} <span class="config-tag">config #{pair['config_letter']}</span></h1>
<div class="progress"><div></div></div>
<div class="meta">Rated: {n_done} / {n_total}</div>

<h2>Question</h2>
<div class="question">{md_to_html(pair['question'])}</div>

<h2>Retrieved context ({len(pair['retrieved_texts'])} document(s))</h2>
{docs_html}

<h2>System answer</h2>
<div class="answer">{md_to_html(pair['answer'])}</div>

<div class="rubric">
<b>How well is the answer supported by the retrieved context?</b>
<ul>
  <li><b>5</b> -- every assertion explicitly supported</li>
  <li><b>4</b> -- main assertions supported, minor unverifiable details OK</li>
  <li><b>3</b> -- about half supported / abstains when context has the answer</li>
  <li><b>2</b> -- only fragments supported</li>
  <li><b>1</b> -- context essentially does not support the answer</li>
</ul>
<p>If the answer is an honest abstention ("I don't know based on context") AND the context indeed does not contain the answer -- rate <b>5</b>.</p>
<p>If the answer is an abstention but the context DOES contain the answer -- rate <b>2</b> or <b>3</b>.</p>
</div>

<form method="POST" action="/rate" class="buttons">
  <input type="hidden" name="pair_id" value="{pair['pair_id']}">
  <button type="submit" name="rating" value="1">1</button>
  <button type="submit" name="rating" value="2">2</button>
  <button type="submit" name="rating" value="3">3</button>
  <button type="submit" name="rating" value="4">4</button>
  <button type="submit" name="rating" value="5">5</button>
  <button type="submit" name="rating" value="skip">Skip</button>
</form>

</body></html>
"""


class AnnotationHandler(BaseHTTPRequestHandler):
    sample = []
    ann_path = None
    ann = {}

    def log_message(self, fmt, *args):
        pass  # silence default access log

    def do_GET(self):
        if self.path == "/":
            self.serve_next()
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        if self.path != "/rate":
            self.send_response(404); self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8")
        params = parse_qs(body)
        pair_id = params.get("pair_id", [None])[0]
        rating = params.get("rating", [None])[0]
        if pair_id is None or rating is None:
            self.send_response(400); self.end_headers(); return
        # Find config_letter for this pair
        cfg = None
        for p in self.sample:
            if str(p["pair_id"]) == pair_id:
                cfg = p["config_letter"]; break
        try:
            r = int(rating)
        except ValueError:
            r = rating
        self.ann[pair_id] = {
            "pair_id": int(pair_id), "rating": r, "config_letter": cfg,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
        self.ann_path.parent.mkdir(parents=True, exist_ok=True)
        self.ann_path.write_text(json.dumps(self.ann, indent=2))
        self.send_response(303); self.send_header("Location", "/"); self.end_headers()

    def serve_next(self):
        n_total = len(self.sample)
        rated = {k for k, v in self.ann.items() if v.get("rating") is not None}
        pending = [p for p in self.sample if str(p["pair_id"]) not in rated]
        n_done = n_total - len(pending)
        if not pending:
            html = f"""
            <!doctype html><html><body style="font-family:sans-serif;padding:2em;">
            <h1>All {n_total} pairs rated. Thanks!</h1>
            <p>Saved to <code>{self.ann_path}</code></p>
            <p>You can close this tab.</p>
            </body></html>
            """
        else:
            html = render_page(pending[0], n_done, n_total)
        self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=Path,
                    default=REPO / "reports/neurips/human_eval_sample.json")
    ap.add_argument("--ann", type=Path,
                    default=REPO / "reports/neurips/human_eval_annotations.json")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    if not args.sample.exists():
        print(f"Sample not found at {args.sample}.", file=sys.stderr)
        print("Run: python3 scripts/build_human_eval_sample.py", file=sys.stderr)
        sys.exit(1)

    AnnotationHandler.sample = json.loads(args.sample.read_text())
    AnnotationHandler.ann_path = args.ann
    if args.ann.exists():
        try:
            AnnotationHandler.ann = json.loads(args.ann.read_text())
        except Exception:
            AnnotationHandler.ann = {}

    print(f"\nLoaded {len(AnnotationHandler.sample)} pairs.")
    print(f"Annotations saved to: {args.ann}")
    print(f"\n  Open http://{args.host}:{args.port}/ in your browser.")
    print(f"  Ctrl-C to stop (your progress is autosaved).\n")

    httpd = HTTPServer((args.host, args.port), AnnotationHandler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped. Resume with the same command.")


if __name__ == "__main__":
    main()
