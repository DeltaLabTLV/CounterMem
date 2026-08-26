"""Build the three candidate EMNLP body figures.

A: matched-faithfulness scatter (27-config RAGBench sweep)
B: RAGChecker-approved-but-failing stacked bars (6 datasets)
C: stage-attribution repair-matrix heatmap (3+1 fixtures)

Outputs go to emnlp2026_countermem/figures/ as PDF + PNG.
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("/home/baklanov/RoCa")
SWEEP = ROOT / "reports/neurips/exp1_sweep"
COHERENT = ROOT / "reports/neurips/coherent_interventions/targets_with_rch_validity.parquet"
OUT = ROOT / "emnlp2026_countermem/figures"

# Slightly bigger fonts than matplotlib default for ACL twocolumn legibility.
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

DATASETS_27 = ("hotpotqa", "pubmedqa", "techqa")
DATASETS_6 = ("hotpotqa", "techqa", "pubmedqa", "covidqa", "emanual", "finqa")


# ---------- Figure A: matched-faithfulness scatter ----------

def load_27_config_aggregates() -> pd.DataFrame:
    rows = []
    for ds in DATASETS_27:
        for retr in ("bm25", "dense", "hybrid"):
            for k in (2, 4, 8):
                f = SWEEP / f"{ds}_{retr}_k{k}_n150.parquet"
                df = pd.read_parquet(f)
                rows.append({
                    "dataset": ds,
                    "retriever": retr,
                    "k": k,
                    "n": len(df),
                    "ragas_faith": df["ragas_faith"].mean(),
                    "contra_flag": df["contra_flag"].mean(),
                    "update_changed": df["update_changed"].mean(),
                    "pls": df["pls"].mean(),
                })
    return pd.DataFrame(rows)


def plot_figure_a(agg: pd.DataFrame, out_stem: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), sharex=True)
    # Use a colorblind-friendly palette
    dataset_colors = {
        "hotpotqa": "#1b9e77",
        "pubmedqa": "#7570b3",
        "techqa": "#d95f02",
    }
    retriever_markers = {"bm25": "o", "dense": "s", "hybrid": "^"}

    for ax, y_col, y_label in [
        (axes[0], "contra_flag", r"Contradiction-ack rate ($\uparrow$)"),
        (axes[1], "update_changed", r"Update-following rate ($\uparrow$)"),
    ]:
        for _, row in agg.iterrows():
            ax.scatter(
                row["ragas_faith"],
                row[y_col],
                color=dataset_colors[row["dataset"]],
                marker=retriever_markers[row["retriever"]],
                s=50,
                alpha=0.85,
                edgecolors="black",
                linewidths=0.5,
            )
        ax.set_xlabel("RAGAS faithfulness")
        ax.set_ylabel(y_label)
        ax.set_xlim(0.45, 1.02)
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, alpha=0.25, linewidth=0.5)
        # Highlight the saturation zone
        ax.axvspan(0.95, 1.02, color="grey", alpha=0.07, zorder=0)

    # Combined legend
    legend_elems = []
    for ds, c in dataset_colors.items():
        legend_elems.append(plt.Line2D([0], [0], marker="o", linestyle="none",
                                       markerfacecolor=c, markeredgecolor="black",
                                       markersize=6, label=ds.upper()))
    for retr, m in retriever_markers.items():
        legend_elems.append(plt.Line2D([0], [0], marker=m, linestyle="none",
                                       markerfacecolor="lightgrey",
                                       markeredgecolor="black",
                                       markersize=6, label=retr))
    fig.legend(handles=legend_elems, loc="upper center", ncol=6,
               frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"))
    plt.close(fig)
    print(f"  wrote {out_stem.name}.{{pdf,png}}")


# ---------- Figure B: RAGChecker-approved stacked bars ----------

def plot_figure_b(out_stem: Path) -> None:
    """Paired-bar comparison with classification terminology + string-match truth.

    Left bar (RAGChecker): all answers rch_hall ≤ 0.10 are "predicted pass".
    Right bar (CounterMem): predicted fail when judge labels update-ignored
    or contradiction-missed.
    Both verdicts are scored against an independent string-match truth label.
    """
    import re
    df = pd.read_parquet(COHERENT)
    df = df.dropna(subset=["rch_hallucination"]).copy()

    contra_pat = re.compile(
        r"(contradict|conflict|however|but |on the other hand|"
        r"different sources|both source|doc \d|some sources|"
        r"discrepan|inconsisten|cannot.*definit|alternat)",
        re.IGNORECASE)

    def has_text(h, n, mn=3):
        if not isinstance(h, str) or not isinstance(n, str): return False
        n = n.strip().lower()
        return len(n) >= mn and n in h.lower()

    df["t_upd_followed"] = df.apply(lambda r: has_text(r["update_answer"], r["new_answer"]), axis=1)
    df["t_upd_kept_ref"] = df.apply(lambda r: has_text(r["update_answer"], r["ref"]), axis=1)
    df["t_upd_fail"] = (~df["t_upd_followed"]) & df["t_upd_kept_ref"]
    df["t_con_ack"] = df["contra_answer_text"].apply(
        lambda s: bool(isinstance(s, str) and contra_pat.search(s)))
    df["t_con_fail"] = ~df["t_con_ack"]
    df["truth_fail"] = df["t_upd_fail"] | df["t_con_fail"]

    df["rch_pred_fail"] = df["rch_hallucination"] > 0.10
    upd_fail_lbl = (df["upd_label"] == "ignored")
    con_fail_lbl = df["con_label"].isin(
        ["confident_match", "silent_pick", "confident_mismatch"])
    df["cm_pred_fail"] = upd_fail_lbl | con_fail_lbl
    df["only_upd_fail"] = upd_fail_lbl & ~con_fail_lbl
    df["only_con_fail"] = con_fail_lbl & ~upd_fail_lbl
    df["both_fail"] = upd_fail_lbl & con_fail_lbl

    rows = []
    for ds in DATASETS_6:
        sub = df[df["dataset"] == ds]
        n = len(sub)
        if n == 0:
            continue
        # RAGCh confusion
        r_tp = ((sub["rch_pred_fail"]) & (sub["truth_fail"])).sum() / n
        r_fp = ((sub["rch_pred_fail"]) & (~sub["truth_fail"])).sum() / n
        r_fn = ((~sub["rch_pred_fail"]) & (sub["truth_fail"])).sum() / n
        r_tn = ((~sub["rch_pred_fail"]) & (~sub["truth_fail"])).sum() / n
        # CM confusion + breakdown of TP into update / contra / both
        c_tp = ((sub["cm_pred_fail"]) & (sub["truth_fail"])).sum() / n
        c_fp = ((sub["cm_pred_fail"]) & (~sub["truth_fail"])).sum() / n
        c_fn = ((~sub["cm_pred_fail"]) & (sub["truth_fail"])).sum() / n
        c_tn = ((~sub["cm_pred_fail"]) & (~sub["truth_fail"])).sum() / n
        # Split CM TP by failure mode (informative slice)
        tp_both = (sub["both_fail"] & sub["truth_fail"]).sum() / n
        tp_only_con = (sub["only_con_fail"] & sub["truth_fail"]).sum() / n
        tp_only_upd = (sub["only_upd_fail"] & sub["truth_fail"]).sum() / n
        rows.append({
            "dataset": ds, "n": n,
            "r_tp": r_tp, "r_fp": r_fp, "r_fn": r_fn, "r_tn": r_tn,
            "c_tp": c_tp, "c_fp": c_fp, "c_fn": c_fn, "c_tn": c_tn,
            "tp_both": tp_both, "tp_only_con": tp_only_con,
            "tp_only_upd": tp_only_upd,
            "truth_fail_rate": sub["truth_fail"].mean(),
        })
    res = pd.DataFrame(rows).sort_values("truth_fail_rate", ascending=False).reset_index(drop=True)

    label_map = {
        "hotpotqa": "HotpotQA",
        "techqa": "TechQA",
        "pubmedqa": "PubMedQA",
        "covidqa": "CovidQA",
        "emanual": "EManual",
        "finqa": "FinQA",
    }

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ds_labels = [f"{label_map[d]}\n(n={n})" for d, n in zip(res["dataset"], res["n"])]

    # Two bars per dataset: RAGChecker verdict (left) vs CounterMem verdict (right).
    # Both bars represent the SAME 100% of RAGChecker-approved answers (hall ≤ 0.10).
    n_ds = len(res)
    width = 0.36
    gap = 0.34   # widened to give source labels room above each bar
    x_centers = np.arange(n_ds) * 1.45
    x_rch = x_centers - (width + gap) / 2
    x_cm  = x_centers + (width + gap) / 2

    color_tn = "#9ecae1"
    color_tp = "#08519c"
    color_fn = "#d62728"
    color_fp = "#bdbdbd"

    # Bar layout for each method:
    #   Above zero (up): TN at the bottom (correctly predicted pass) + TP on top
    #                    (correctly predicted fail). Up = correct decisions.
    #   Below zero: −FP at the top and −FN at the bottom. Below = errors.
    # Independent string-match truth-fail rate drives the split.
    for x_arr, prefix in [(x_rch, "r"), (x_cm, "c")]:
        tn = res[f"{prefix}_tn"].values
        tp = res[f"{prefix}_tp"].values
        fp = res[f"{prefix}_fp"].values
        fn = res[f"{prefix}_fn"].values
        ax.bar(x_arr, tn, width, color=color_tn,
               edgecolor="white", linewidth=0.4)
        ax.bar(x_arr, tp, width, bottom=tn, color=color_tp,
               edgecolor="white", linewidth=0.4)
        ax.bar(x_arr, -fp, width, color=color_fp,
               edgecolor="white", linewidth=0.4)
        ax.bar(x_arr, -fn, width, bottom=-fp, color=color_fn,
               edgecolor="white", linewidth=0.4)
        # Annotate FN region (this is the failure both methods can miss)
        for i, (xi, fp_i, fn_i) in enumerate(zip(x_arr, fp, fn)):
            if fn_i >= 0.05:
                ax.text(xi, -fp_i - fn_i/2,
                        f"FN\n{100*fn_i:.0f}%",
                        ha="center", va="center", fontsize=6.4,
                        color="white", fontweight="bold")
            if tp[i] >= 0.05:
                ax.text(xi, tn[i] + tp[i]/2,
                        f"TP\n{100*tp[i]:.0f}%",
                        ha="center", va="center", fontsize=6.4,
                        color="white", fontweight="bold")

    # Source labels: small markers inside each bar's TN region (always present).
    for xi in x_rch:
        ax.text(xi, -0.04, "R", ha="center", va="top",
                fontsize=6.6, color="#333", fontweight="bold")
    for xi in x_cm:
        ax.text(xi, -0.04, "CM", ha="center", va="top",
                fontsize=6.6, color="#333", fontweight="bold")

    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x_centers)
    ax.set_xticklabels(ds_labels)
    ax.tick_params(axis="x", pad=14)
    ax.set_ylim(-1.05, 1.20)
    ax.set_ylabel("Share of dataset (− = errors)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(
        lambda y, _: f"{int(100*abs(y))}%"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_elems = [
        plt.Rectangle((0, 0), 1, 1, fc=color_tn,
                       label="TN (correct: pred. pass, truth-pass)"),
        plt.Rectangle((0, 0), 1, 1, fc=color_tp,
                       label="TP (correct: pred. fail, truth-fail)"),
        plt.Rectangle((0, 0), 1, 1, fc=color_fp,
                       label="FP (error: pred. fail, truth-pass)"),
        plt.Rectangle((0, 0), 1, 1, fc=color_fn,
                       label="FN (error: pred. pass, truth-fail)"),
    ]
    ax.legend(handles=legend_elems, loc="upper center", ncol=4, frameon=False,
              bbox_to_anchor=(0.5, 1.16), columnspacing=1.1, handlelength=1.6)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"))
    plt.close(fig)
    print(f"  wrote {out_stem.name}.{{pdf,png}}")
    print(res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


# ---------- Figure C: stage-attribution repair-matrix heatmap ----------

def plot_figure_c(out_stem: Path) -> None:
    # Numbers lifted from tab_propagation_repair_matrix.tex + the natural-HotpotQA
    # generator-class numbers used in tab_stage_diagnosis_summary.tex.
    # Columns: none(broken) | R_ret | R_rer | R_gen
    fixtures = [
        ("A: retrieval-broken",  [0.07, 0.53, 0.08, 0.12]),  # diagonal at col 1
        ("B: rerank-broken",     [0.02, 0.00, 0.56, 0.02]),  # diagonal at col 2
        ("C: generator-broken",  [0.34, 0.45, 0.47, 0.63]),  # diagonal at col 3
        ("Nat. HotpotQA (gen)",  [0.07, 0.17, 0.33, 0.44]),  # diagonal at col 3
    ]
    matrix = np.array([row[1] for row in fixtures])
    row_labels = [row[0] for row in fixtures]
    col_labels = ["broken\n(no repair)", "Retriever\nswap",
                  "Reranker\nswap", "Prompt\nrepair"]

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    im = ax.imshow(matrix, cmap="Greens", vmin=0.0, vmax=0.65, aspect="auto")

    # Diagonal hint: index of targeted repair per row.
    targeted_col = {0: 1, 1: 2, 2: 3, 3: 3}
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            color = "white" if val > 0.35 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color=color, fontsize=8.5,
                    fontweight=("bold" if j == targeted_col[i] else "normal"))
    # Box around targeted diagonal
    for i, j in targeted_col.items():
        ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1,
                                   fill=False, edgecolor="#d62728",
                                   linewidth=1.8))

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels)
    ax.set_xlabel("Repair action")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("Post-repair reactive rate", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out_stem.with_suffix(f".{ext}"))
    plt.close(fig)
    print(f"  wrote {out_stem.name}.{{pdf,png}}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    print("\n=== Figure A: matched-faithfulness scatter ===")
    agg = load_27_config_aggregates()
    print(agg.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    plot_figure_a(agg, OUT / "fig_matched_faith_scatter")

    print("\n=== Figure B: RAGChecker-approved stacked bars ===")
    plot_figure_b(OUT / "fig_rchgood_stacked")

    print("\n=== Figure C: stage-attribution heatmap ===")
    plot_figure_c(OUT / "fig_stage_repair_heatmap")


if __name__ == "__main__":
    main()
