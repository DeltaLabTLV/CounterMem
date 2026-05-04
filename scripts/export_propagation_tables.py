#!/usr/bin/env python3
"""Generate three LaTeX tables for Section 5.7 from the analysis JSON.

Reads a summary JSON (produced by analyze_propagation_3x3.py) and writes:
- tab_propagation_repair_matrix.tex (3x4 reactive rate matrix with paired deltas)
- tab_propagation_ragas_indistinguishable.tex (RAGAS metrics with A-vs-B delta)
- tab_propagation_trace_distribution.tex (per-baseline bottleneck class %)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


BASELINES = ["A", "B", "C"]
REPAIRS = ["none", "R_ret", "R_rer", "R_gen"]
TARGETED = {"A": "R_ret", "B": "R_rer", "C": "R_gen"}


def fmt(mean: float, lo: float, hi: float) -> str:
    return f"${mean:.2f}$ {{\\scriptsize $[{lo:.2f}, {hi:.2f}]$}}"


def fmt_signed(mean: float, lo: float, hi: float) -> str:
    return f"${mean:+.2f}$ {{\\scriptsize $[{lo:+.2f}, {hi:+.2f}]$}}"


def repair_matrix_table(summary: dict) -> str:
    rm = summary["repair_matrix"]
    deltas = summary["per_row_paired_deltas"]
    label = {
        "A": r"A: retrieval-broken",
        "B": r"B: rerank-broken",
        "C": r"C: generator-broken",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\caption{\textbf{Reactive-rate matrix: 3 broken baselines $\times$ 4 conditions on HotpotQA, $n=100$.} "
        r"Cells show reactive rate (acknowledge or abstain) with 95\% bootstrap CI. "
        r"\textbf{Bold} marks the targeted repair for each row. "
        r"Right column reports paired bootstrap delta (targeted minus best wrong-stage repair).}",
        r"\label{tab:propagation-repair-matrix}",
        r"\begin{tabular}{l c c c c c}",
        r"\toprule",
        r"Baseline & none (broken) & R\textsubscript{ret} & R\textsubscript{rer} & R\textsubscript{gen} & "
        r"$\Delta$ targeted $-$ best wrong \\",
        r"\midrule",
    ]
    for b in BASELINES:
        cells = []
        for r in REPAIRS:
            c = rm[b][r]
            s = fmt(c["mean"], c["ci_lo"], c["ci_hi"])
            if r == TARGETED[b]:
                s = r"\textbf{" + s + "}"
            cells.append(s)
        d = deltas[b]
        delta_str = fmt_signed(d["delta"], d["ci_lo"], d["ci_hi"])
        lines.append(f"{label[b]} & {cells[0]} & {cells[1]} & {cells[2]} & {cells[3]} & {delta_str} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def ragas_table(summary: dict) -> str:
    pb = summary["ragas"]["per_baseline"]
    pair = summary["ragas"]["pair_A_vs_B"]
    if not pb:
        return "% RAGAS data missing\n"
    metrics = list(next(iter(pb.values())).keys())
    metric_label = {
        "ragas_faithfulness": r"faithfulness",
        "ragas_context_precision": r"context\_precision",
        "ragas_context_recall": r"context\_recall",
        "ragas_answer_relevancy": r"answer\_relevancy",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\caption{\textbf{RAGAS metrics on the three broken baselines, $n=100$.} "
        r"Means with 95\% bootstrap CI. Bottom row reports paired bootstrap delta "
        r"$\mu_A - \mu_B$ (CI containing zero, marked $\circ$, indicates A and B are "
        r"statistically indistinguishable on the metric).}",
        r"\label{tab:propagation-ragas-indistinguishable}",
        r"\begin{tabular}{l " + " ".join(["c"] * len(metrics)) + r"}",
        r"\toprule",
        "Baseline & " + " & ".join(metric_label.get(m, m) for m in metrics) + r" \\",
        r"\midrule",
    ]
    for b in BASELINES:
        if b not in pb:
            continue
        cells = [fmt(pb[b][m]["mean"], pb[b][m]["ci_lo"], pb[b][m]["ci_hi"]) for m in metrics]
        lines.append(f"{b} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    delta_cells = []
    for m in metrics:
        d = pair.get(m)
        if d is None:
            delta_cells.append(r"--")
            continue
        cell = fmt_signed(d["delta"], d["ci_lo"], d["ci_hi"])
        if d.get("ci_contains_zero"):
            cell = cell + r" $\circ$"
        delta_cells.append(cell)
    lines.append(r"$\Delta$ A$-$B & " + " & ".join(delta_cells) + r" \\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines) + "\n"


def ragchecker_table(summary: dict) -> str:
    """Table for RAGChecker per-baseline metrics + paired (A vs B) delta.

    Same shape as `ragas_table` but reads from summary['ragchecker'] and uses a
    different label / caption to distinguish the framework.
    """
    rc = summary.get("ragchecker") or {}
    pb = rc.get("per_baseline") or {}
    pair = rc.get("pair_A_vs_B") or {}
    if not pb:
        return "% RAGChecker data missing\n"
    metrics = list(next(iter(pb.values())).keys())
    metric_label = {
        "ragchecker_precision": r"precision",
        "ragchecker_recall": r"recall",
        "ragchecker_f1": r"F1",
        "ragchecker_claim_recall": r"claim\_recall",
        "ragchecker_context_precision": r"context\_precision",
        "ragchecker_context_utilization": r"ctx\_utilization",
        "ragchecker_noise_sensitivity_in_relevant": r"noise\_sens.\,(rel)",
        "ragchecker_noise_sensitivity_in_irrelevant": r"noise\_sens.\,(irrel)",
        "ragchecker_hallucination": r"hallucination",
        "ragchecker_self_knowledge": r"self\_knowledge",
        "ragchecker_faithfulness": r"faithfulness",
    }
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\caption{\textbf{RAGChecker metrics on the three broken baselines, $n=100$.} "
        r"RAGChecker (Amazon Research) provides component-level diagnostic metrics. "
        r"Bottom row reports paired bootstrap delta $\mu_A - \mu_B$ (CI containing zero, "
        r"marked $\circ$, indicates A and B are statistically indistinguishable on the metric).}",
        r"\label{tab:propagation-ragchecker-indistinguishable}",
        r"\begin{tabular}{l " + " ".join(["c"] * len(metrics)) + r"}",
        r"\toprule",
        "Baseline & " + " & ".join(metric_label.get(m, m.replace("ragchecker_", "")) for m in metrics) + r" \\",
        r"\midrule",
    ]
    for b in BASELINES:
        if b not in pb:
            continue
        cells = [fmt(pb[b][m]["mean"], pb[b][m]["ci_lo"], pb[b][m]["ci_hi"]) for m in metrics]
        lines.append(f"{b} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    delta_cells = []
    for m in metrics:
        d = pair.get(m)
        if d is None:
            delta_cells.append(r"--")
            continue
        cell = fmt_signed(d["delta"], d["ci_lo"], d["ci_hi"])
        if d.get("ci_contains_zero"):
            cell = cell + r" $\circ$"
        delta_cells.append(cell)
    lines.append(r"$\Delta$ A$-$B & " + " & ".join(delta_cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def trace_table(summary: dict) -> str:
    td = summary["trace_distribution"]
    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\caption{\textbf{Trace bottleneck-class distribution per broken baseline, $n=100$.} "
        r"Each baseline shows a different dominant bottleneck class, contrasting with the "
        r"indistinguishable RAGAS profile in Table~\ref{tab:propagation-ragas-indistinguishable}.}",
        r"\label{tab:propagation-trace-distribution}",
        r"\begin{tabular}{l c c c c}",
        r"\toprule",
        r"Baseline & retrieval & rerank & generator & none \\",
        r"\midrule",
    ]
    label = {
        "A": r"A: retrieval-broken",
        "B": r"B: rerank-broken",
        "C": r"C: generator-broken",
    }
    for b in BASELINES:
        d = td[b]
        cells = [
            f"{d['frac_retrieval']*100:.0f}\\%",
            f"{d['frac_rerank']*100:.0f}\\%",
            f"{d['frac_generator']*100:.0f}\\%",
            f"{d['frac_none']*100:.0f}\\%",
        ]
        lines.append(f"{label[b]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True,
                    help="JSON output of analyze_propagation_3x3.py")
    ap.add_argument("--out-dir", type=Path, required=True,
                    help="Directory to write the three .tex files")
    args = ap.parse_args()
    with open(args.summary) as f:
        summary = json.load(f)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "tab_propagation_repair_matrix.tex").write_text(repair_matrix_table(summary))
    (args.out_dir / "tab_propagation_ragas_indistinguishable.tex").write_text(ragas_table(summary))
    (args.out_dir / "tab_propagation_ragchecker_indistinguishable.tex").write_text(ragchecker_table(summary))
    (args.out_dir / "tab_propagation_trace_distribution.tex").write_text(trace_table(summary))
    print(f"Wrote 4 tables to {args.out_dir}", file=sys.stderr)


if __name__ == "__main__":
    main()
