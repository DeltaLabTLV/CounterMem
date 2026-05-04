#!/bin/bash
# Run the CounterMem experiments against the Claude Haiku API.
# Approximate API cost: a few USD for the full sweep.

# Load environment variables from .env if present.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ -f "$PROJECT_ROOT/.env" ]; then
    set -a
    source "$PROJECT_ROOT/.env"
    set +a
    echo "Loaded .env from $PROJECT_ROOT/.env"
else
    echo "Warning: no .env at $PROJECT_ROOT/.env"
    echo "  Create one with ANTHROPIC_API_KEY=your_key_here, or export it directly."
fi

if [ -z "$ANTHROPIC_API_KEY" ] || [ "$ANTHROPIC_API_KEY" = "your_key_here" ]; then
    echo "Error: ANTHROPIC_API_KEY is not set."
    exit 1
fi

echo "ANTHROPIC_API_KEY set (length: ${#ANTHROPIC_API_KEY})"

# Stop any previous runs.
pkill -f "countermem.*full"

# Launch Claude Haiku sweeps.
python3 scripts/countermem_ragbench_ollama.py \
  --data data/ragbench/ragbench_all.parquet \
  --config hotpotqa --split validation \
  --use-semantic \
  --limit 424 \
  --base-url "https://api.anthropic.com" \
  --model "claude-3-haiku-20240307" \
  --api-key "$ANTHROPIC_API_KEY" \
  --checkpoint-interval 10 \
  --out reports/countermem_hotpotqa_val_claude.parquet \
  2>&1 | tee /tmp/countermem_hotpotqa_claude.log &

python3 scripts/countermem_ragbench_ollama.py \
  --data data/ragbench/ragbench_all.parquet \
  --config techqa --split validation \
  --use-semantic \
  --limit 304 \
  --base-url "https://api.anthropic.com" \
  --model "claude-3-haiku-20240307" \
  --api-key "$ANTHROPIC_API_KEY" \
  --checkpoint-interval 10 \
  --out reports/countermem_techqa_val_claude.parquet \
  2>&1 | tee /tmp/countermem_techqa_claude.log &

python3 scripts/countermem_ragbench_ollama.py \
  --data data/ragbench/ragbench_all.parquet \
  --config pubmedqa --split validation \
  --use-semantic \
  --limit 500 \
  --base-url "https://api.anthropic.com" \
  --model "claude-3-haiku-20240307" \
  --api-key "$ANTHROPIC_API_KEY" \
  --checkpoint-interval 10 \
  --out reports/countermem_pubmedqa_val_claude.parquet \
  2>&1 | tee /tmp/countermem_pubmedqa_claude.log &

python3 scripts/run_expertqa_countermem_ollama.py \
  --data data/ExpertQA/expertqa_flat.parquet \
  --limit 500 \
  --out reports/countermem_expertqa_claude.parquet \
  2>&1 | tee /tmp/countermem_expertqa_claude.log &

echo "All Claude Haiku runs launched in the background."
echo "Tail logs with: tail -f /tmp/countermem_*_claude.log"
echo "Checkpoints are written every 10 examples."
