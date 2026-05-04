#!/bin/bash
# Запуск CounterMem экспериментов с Claude Haiku API
# Стоимость: ~$3-4 за все эксперименты

# Загрузить переменные окружения из .env файла (если существует)
# Это безопасный способ хранения API ключей без попадания в логи
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

if [ -f "$PROJECT_ROOT/.env" ]; then
    # Загрузить .env файл, игнорируя комментарии и пустые строки
    set -a
    source "$PROJECT_ROOT/.env"
    set +a
    echo "✓ Загружен .env файл из $PROJECT_ROOT/.env"
else
    echo "⚠ Предупреждение: файл .env не найден в $PROJECT_ROOT/.env"
    echo "  Создайте файл .env с содержимым: ANTHROPIC_API_KEY=your_key_here"
    echo "  Или установите переменную окружения: export ANTHROPIC_API_KEY=your_key_here"
fi

# Проверить, что ключ установлен
if [ -z "$ANTHROPIC_API_KEY" ] || [ "$ANTHROPIC_API_KEY" = "your_key_here" ]; then
    echo "❌ Ошибка: ANTHROPIC_API_KEY не установлен или имеет значение по умолчанию"
    echo "  Установите ключ в файле .env или через переменную окружения"
    exit 1
fi

echo "✓ ANTHROPIC_API_KEY установлен (длина: ${#ANTHROPIC_API_KEY} символов)"

# Остановить старые эксперименты
pkill -f "roca.*full"

# Запустить с Claude Haiku
python3 scripts/roca_ragbench_ollama.py \
  --data data/ragbench/ragbench_all.parquet \
  --config hotpotqa --split validation \
  --use-semantic \
  --limit 424 \
  --base-url "https://api.anthropic.com" \
  --model "claude-3-haiku-20240307" \
  --api-key "$ANTHROPIC_API_KEY" \
  --checkpoint-interval 10 \
  --out reports/roca_hotpotqa_val_claude.parquet \
  2>&1 | tee /tmp/roca_hotpotqa_claude.log &

python3 scripts/roca_ragbench_ollama.py \
  --data data/ragbench/ragbench_all.parquet \
  --config techqa --split validation \
  --use-semantic \
  --limit 304 \
  --base-url "https://api.anthropic.com" \
  --model "claude-3-haiku-20240307" \
  --api-key "$ANTHROPIC_API_KEY" \
  --checkpoint-interval 10 \
  --out reports/roca_techqa_val_claude.parquet \
  2>&1 | tee /tmp/roca_techqa_claude.log &

python3 scripts/roca_ragbench_ollama.py \
  --data data/ragbench/ragbench_all.parquet \
  --config pubmedqa --split validation \
  --use-semantic \
  --limit 500 \
  --base-url "https://api.anthropic.com" \
  --model "claude-3-haiku-20240307" \
  --api-key "$ANTHROPIC_API_KEY" \
  --checkpoint-interval 10 \
  --out reports/roca_pubmedqa_val_claude.parquet \
  2>&1 | tee /tmp/roca_pubmedqa_claude.log &

python3 scripts/run_expertqa_roca_ollama.py \
  --data data/ExpertQA/expertqa_flat.parquet \
  --limit 500 \
  --out reports/roca_expertqa_claude.parquet \
  2>&1 | tee /tmp/roca_expertqa_claude.log &

echo "Все эксперименты запущены с Claude Haiku"
echo "Мониторинг: tail -f /tmp/roca_*_claude.log"
echo "Checkpoints сохраняются каждые 10 примеров"
