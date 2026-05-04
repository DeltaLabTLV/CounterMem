#!/bin/bash
# Master runner for Experiment 1: 3 datasets × 3 retrievers × 3 k values.
# Skips CNS (computed separately in Exp 4). Workers=6.
set -uo pipefail

cd "$(dirname "$0")/.."

DATASETS=("$@")
if [[ ${#DATASETS[@]} -eq 0 ]]; then
  DATASETS=(hotpotqa techqa pubmedqa)
fi

LIMIT=${LIMIT:-150}
WORKERS=${WORKERS:-6}
OUT=reports/neurips/exp1_sweep
mkdir -p "$OUT"

for DS in "${DATASETS[@]}"; do
  for RET in bm25 dense hybrid; do
    for K in 2 4 8; do
      OUT_F="$OUT/${DS}_${RET}_k${K}_n${LIMIT}.parquet"
      if [[ -f "$OUT_F" ]]; then
        echo "[skip] $OUT_F already exists"
        continue
      fi
      echo "=== $DS / $RET / k=$K ==="
      PYTHONPATH=. python3 scripts/run_e2e_retriever_sweep.py \
        --dataset "$DS" --retriever "$RET" --k "$K" \
        --limit "$LIMIT" --seed 0 --workers "$WORKERS" --skip-cns \
        --resume --out "$OUT_F" 2>&1 | tail -8
    done
  done
done

echo "Done. Reports in $OUT"
