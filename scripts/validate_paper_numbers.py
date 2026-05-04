#!/usr/bin/env python3
"""
Lightweight consistency checks between `main.tex` and saved experiment artifacts.

This is not a full LaTeX build; it simply recomputes a small set of headline
numbers from `reports/` and asserts they appear in the paper with expected rounding.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Check:
    name: str
    expected_substrings: tuple[str, ...]


def round3(x: float) -> str:
    return f"{x:.3f}"


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    tex_path = root / "main.tex"
    tex = tex_path.read_text(encoding="utf-8")

    def expand_inputs(s: str, base_dir: Path, seen: set[Path] | None = None) -> str:
        """
        Recursively expand \\input{...} directives so checks can match numbers
        that live in generated tables under `reports/`.
        """
        if seen is None:
            seen = set()

        out: list[str] = []
        for line in s.splitlines():
            out.append(line)
            if "\\input{" not in line:
                continue
            # Support simple one-line \\input{path} patterns (as used in this repo).
            start = line.find("\\input{")
            end = line.find("}", start)
            if start == -1 or end == -1:
                continue
            rel = line[start + len("\\input{") : end].strip()
            if not rel:
                continue
            p = (base_dir / rel).resolve()
            if p in seen or not p.exists():
                continue
            seen.add(p)
            out.append(f"% --- BEGIN INPUT: {rel} ---")
            out.append(expand_inputs(p.read_text(encoding="utf-8"), p.parent, seen))
            out.append(f"% --- END INPUT: {rel} ---")
        return "\n".join(out)

    tex_expanded = expand_inputs(tex, root)

    checks: list[Check] = []

    # End-to-end canary leak (optional): only check if the paper explicitly quotes these values.
    if "overall canary leak" in tex_expanded.lower():
        end2end = pd.read_parquet(root / "reports/end2end_full_faiss/end2end_combined.parquet")
        canary_hot = float(end2end[end2end["dataset"] == "hotpotqa"]["canary_leak"].mean())
        canary_tech = float(end2end[end2end["dataset"] == "techqa"]["canary_leak"].mean())
        canary_pub = float(end2end[end2end["dataset"] == "pubmedqa"]["canary_leak"].mean())
        checks.append(
            Check(
                name="end2end_canary",
                expected_substrings=(
                    round3(canary_hot),
                    round3(canary_tech),
                    round3(canary_pub),
                ),
            )
        )

    # End-to-end k-sweep (HotpotQA, FAISS): PLS at k=2 and k=6.
    # Prefer the fixed-null artifact (null answer computed once per query and reused across k),
    # but fall back to the legacy combined file if needed.
    ksweep_path = root / "reports/recomputed_20260121_ablations/end2end_hotpotqa_faiss_k_sweep_n200_basepls_fixednull.parquet"
    if not ksweep_path.exists():
        ksweep_path = root / "reports/end2end_ablations_hotpotqa_faiss/end2end_hotpotqa_faiss_k_sweep_n200_basepls_combined.parquet"
    ksweep = pd.read_parquet(ksweep_path)
    pls_k2 = float(ksweep[ksweep["k"] == 2]["pls"].mean())
    pls_k6 = float(ksweep[ksweep["k"] == 6]["pls"].mean())
    checks.append(
        Check(
            name="end2end_k_sweep_pls",
            expected_substrings=(f"{round3(pls_k2)}", f"{round3(pls_k6)}"),
        )
    )

    # Fixed-candidates k-sweep (HotpotQA, n=40): base quality / PLS.
    fixed_k = pd.read_parquet(root / "reports/k_sweep_hotpotqa_40.parquet")
    for k in [1, 2, 4]:
        g = fixed_k[fixed_k["k"] == k]
        base = float(np.mean(g["base_quality"]))
        pls = float(np.mean(g["pls"]))
        checks.append(Check(name=f"fixed_k_sweep_k{k}", expected_substrings=(round3(base), round3(pls))))

    # Semantic redundancy table headlines (semantic τ=0.6; jaccard τ=0.55).
    clustering = pd.read_parquet(root / "reports/semantic_clustering/all_clustering_results.parquet")
    for dataset, method, thr, token in [
        ("hotpotqa", "semantic", 0.6, "37.7"),
        ("techqa", "semantic", 0.6, "67.8"),
        ("pubmedqa", "semantic", 0.6, "93.7"),
    ]:
        g = clustering[(clustering["dataset"] == dataset) & (clustering["method"] == method) & (clustering["threshold"] == thr)]
        pct = float((g["max_cluster_size"] > 1).mean() * 100.0)
        checks.append(Check(name=f"redundancy_pct_{dataset}", expected_substrings=(f"{pct:.1f}", token)))

    # Cluster-aware vs vanilla RSS deltas (optional): only check if paper quotes these ablation deltas.
    if "rss_semantic" in tex_expanded.lower() or "vanilla" in tex_expanded.lower() and "rss" in tex_expanded.lower():
        hot = pd.read_parquet(root / "reports/rss_semantic_ablation_hotpotqa_30.parquet")
        tech = pd.read_parquet(root / "reports/rss_semantic_ablation_techqa_30.parquet")
        pub = pd.read_parquet(root / "reports/rss_semantic_ablation_pubmedqa_30.parquet")
        for name, df, n in [("hotpotqa", hot, 30), ("techqa", tech, 30), ("pubmedqa", pub, 30)]:
            sem = float(df["rss_semantic"].mean())
            van = float(df["rss_vanilla"].mean())
            delta = sem - van
            checks.append(
                Check(
                    name=f"rss_delta_{name}",
                    expected_substrings=(str(n), round3(sem), round3(van), f"{delta:+.3f}"),
                )
            )

    # Synthetic redundancy stress test (optional): only check if paper quotes these numbers.
    if "synthetic redundancy" in tex_expanded.lower() or "synred" in tex_expanded.lower():
        syn = pd.read_parquet(root / "reports/synred_stress_test_hotpotqa_20_fixed.parquet")
        ok = syn[syn["error"].fillna("") == ""]
        orig_clusters = float(ok["orig_num_clusters"].mean())
        orig_rss = float(ok["orig_rss"].mean())
        red_rss = float(ok["red_rss"].mean())
        delta_rss = float(ok["delta_rss"].mean())
        checks.append(
            Check(
                name="synred_stress",
                expected_substrings=(
                    f"{orig_clusters:.2f}",
                    f"{orig_rss:.3f}",
                    f"{red_rss:.3f}",
                    f"+{delta_rss:.3f}",
                ),
            )
        )

    failures: list[str] = []
    for chk in checks:
        missing = [s for s in chk.expected_substrings if s not in tex_expanded]
        if missing:
            failures.append(f"{chk.name}: missing {missing}")

    if failures:
        print("FAIL: paper numbers mismatch")
        for f in failures:
            print(" -", f)
        raise SystemExit(1)

    print(f"OK: {len(checks)} checks passed against expanded {tex_path}")


if __name__ == "__main__":
    main()
