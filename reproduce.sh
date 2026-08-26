#!/usr/bin/env bash
#
# reproduce.sh -- end-to-end reproduction harness for the CounterMem submission.
#
# What it does, in order:
#   1. install Python dependencies
#   2. download RAGBench (HotpotQA / TechQA / PubMedQA splits)
#   3. run the CounterMem interventional evaluation on the three RAGBench
#      configs and on ExpertQA via the Claude API
#   4. run the diagnostic taxonomy and propagation analyses
#   5. export LaTeX tables and figures into reports/
#
# Usage:
#   ANTHROPIC_API_KEY=sk-ant-... ./reproduce.sh                # full run
#   ANTHROPIC_API_KEY=sk-ant-... ./reproduce.sh --smoke        # tiny limits, ~5 min
#   ANTHROPIC_API_KEY=sk-ant-... COUNTERMEM_MODEL=claude-3-5-haiku-latest ./reproduce.sh
#
# DelucionQA, the human-grounded ExpertQA validation, RAGAS / RAGChecker
# baselines, and the Qwen3-8B sweeps require additional inputs (a DelucionQA
# checkout, OpenAI / human-label keys, a local Ollama server) and are listed
# separately at the bottom of this script -- comment in the blocks you need.
#
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"

SMOKE=0
for arg in "$@"; do
    case "$arg" in
        --smoke|smoke) SMOKE=1 ;;
        --help|-h)
            sed -n '2,20p' "$0"; exit 0 ;;
    esac
done

if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
    echo "ANTHROPIC_API_KEY is not set. Export it or pass it inline:" >&2
    echo "  ANTHROPIC_API_KEY=sk-ant-... ./reproduce.sh" >&2
    exit 1
fi

MODEL="${COUNTERMEM_MODEL:-claude-3-5-haiku-latest}"
JUDGE_MODEL="${COUNTERMEM_JUDGE_MODEL:-claude-3-5-sonnet-latest}"

if [ "$SMOKE" = 1 ]; then
    LIMIT_HOTPOT=5; LIMIT_TECH=5; LIMIT_PUBMED=5; LIMIT_EXPERTQA=5
    echo "[smoke mode] using --limit 5 for every dataset"
else
    LIMIT_HOTPOT=424; LIMIT_TECH=304; LIMIT_PUBMED=500; LIMIT_EXPERTQA=500
fi

mkdir -p data reports reports/neurips

echo "============================================================"
echo "[1/5] install Python dependencies"
echo "============================================================"
python3 -m pip install --quiet --upgrade pip
python3 -m pip install --quiet -r requirements.txt

echo "============================================================"
echo "[2/5] download RAGBench"
echo "============================================================"
if [ ! -f data/ragbench/ragbench_all.parquet ]; then
    python3 scripts/download_ragbench.py --out data/ragbench
else
    echo "data/ragbench/ragbench_all.parquet already present, skipping"
fi

run_ragbench_eval () {
    local cfg="$1"; local lim="$2"
    local out="reports/countermem_${cfg}_val.parquet"
    if [ -f "$out" ] && [ "$SMOKE" = 0 ]; then
        echo "  $out exists, skipping"
        return
    fi
    python3 scripts/countermem_ragbench_ollama.py \
        --data data/ragbench/ragbench_all.parquet \
        --config "$cfg" --split validation --limit "$lim" \
        --use-semantic --checkpoint-interval 10 \
        --base-url "https://api.anthropic.com" \
        --model "$MODEL" \
        --api-key "$ANTHROPIC_API_KEY" \
        --out "$out"
}

echo "============================================================"
echo "[3/5] CounterMem interventional eval (RAGBench + ExpertQA)"
echo "============================================================"
run_ragbench_eval hotpotqa "$LIMIT_HOTPOT"
run_ragbench_eval techqa  "$LIMIT_TECH"
run_ragbench_eval pubmedqa "$LIMIT_PUBMED"

if [ -f data/ExpertQA/expertqa_flat.parquet ]; then
    if [ ! -f reports/countermem_expertqa.parquet ] || [ "$SMOKE" = 1 ]; then
        python3 scripts/run_expertqa_countermem_ollama.py \
            --data data/ExpertQA/expertqa_flat.parquet \
            --limit "$LIMIT_EXPERTQA" \
            --model "$MODEL" \
            --base-url "https://api.anthropic.com" \
            --api-key "$ANTHROPIC_API_KEY" \
            --out reports/countermem_expertqa.parquet
    fi
else
    echo "  ExpertQA not prepared at data/ExpertQA/expertqa_flat.parquet"
    echo "  Run scripts/prepare_expertqa.py after downloading ExpertQA."
    echo "  Skipping ExpertQA leg."
fi

echo "============================================================"
echo "[4/5] diagnostic taxonomy and propagation analyses"
echo "============================================================"
python3 scripts/exp_diagnostic_taxonomy.py    || echo "  (skipped)"
python3 scripts/analyze_redundancy_ablation.py || echo "  (skipped)"
python3 scripts/analyze_distribution_shift.py  || echo "  (skipped)"
python3 scripts/analyze_retriever_sweep.py     || echo "  (skipped)"

# Propagation 3x3 needs an extra contradictions cache; skip if absent.
if [ -f reports/neurips/exp_targeted_repair_full.contras.json ]; then
    python3 scripts/analyze_propagation_3x3.py || echo "  (analyze_propagation_3x3 failed)"
fi

echo "============================================================"
echo "[5/5] export LaTeX tables and figures"
echo "============================================================"
python3 scripts/export_propagation_tables.py            || echo "  (skipped)"
python3 scripts/plot_propagation_trace_distribution.py  || echo "  (skipped)"

echo
echo "Done. Tables (.tex) and parquet outputs are in reports/."
echo "Map of paper artefacts -> producing scripts is in README.md."

# ---------------------------------------------------------------------------
# Optional follow-ups (uncomment after wiring extra inputs / API keys)
# ---------------------------------------------------------------------------
#
# DelucionQA naturalistic-conflict subset:
#   python3 scripts/exp5_naturalistic_conflict.py        --api-key "$ANTHROPIC_API_KEY"
#   python3 scripts/exp5_naturalistic_conflict_judge.py  --api-key "$ANTHROPIC_API_KEY" --judge-model "$JUDGE_MODEL"
#
# Targeted single-stage repair (needs cached contradictions):
#   python3 scripts/exp_targeted_repair.py   --api-key "$ANTHROPIC_API_KEY" --judge-model "$JUDGE_MODEL"
#   python3 scripts/exp_propagation_3x3.py   --api-key "$ANTHROPIC_API_KEY" --judge-model "$JUDGE_MODEL"
#   python3 scripts/analyze_targeted_repair.py
#
# Coherent-intervention RAGChecker probe (Section 5.3):
#   python3 scripts/coherent_ragchecker.py            --api-key "$ANTHROPIC_API_KEY"
#   python3 scripts/analyze_coherent_interventions.py
#
# Observational baselines:
#   python3 scripts/ragas_propagation_baselines.py
#   python3 scripts/ragchecker_propagation_baselines.py
#   python3 scripts/exp2_multi_judge_comparison.py    --api-key "$ANTHROPIC_API_KEY"
#
# Audit and human-validation (require existing audit / human-label files):
#   python3 scripts/exp3_audit_with_judge.py          --api-key "$ANTHROPIC_API_KEY"
#   python3 scripts/audit_ragbench_judge_orientation.py
#   python3 scripts/analyze_expertqa_human_grounded.py
