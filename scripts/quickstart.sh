#!/usr/bin/env bash
# Быстрый старт: установка + подготовка данных + короткое обучение

set -euo pipefail

cd "$(dirname "$0")/.."

echo "=== aidjest: Установка ==="
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo ""
echo "=== aidjest: Подготовка данных (wikitext-2) ==="
python scripts/download_dataset.py --dataset wikitext_2 --output data

echo ""
echo "=== aidjest: Обучение ==="
python train.py \
  --device auto \
  --precision fp32 \
  --batch_size 1 \
  --seq_len 64 \
  --epochs 1 \
  --max_steps 100 \
  --lr 3e-4 \
  --logging_steps 10

echo ""
echo "=== aidjest: Генерация ==="
python generate.py --device auto --checkpoint checkpoints/latest.pt --prompt "The"
