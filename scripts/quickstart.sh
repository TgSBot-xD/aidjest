#!/usr/bin/env bash
# Быстрый старт: установка + подготовка данных + обучение

set -euo pipefail

cd "$(dirname "$0")"

echo "=== aidjest: Установка ==="
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

echo ""
echo "=== aidjest: Подготовка данных (wikitext-2, ~2M токенов) ==="
python scripts/download_dataset.py --dataset wikitext_2 --output data

echo ""
echo "=== aidjest: Обучение ==="
python train.py --batch_size 16 --seq_len 512 --epochs 3 --lr 3e-3

echo ""
echo "=== aidjest: Генерация ==="
python generate.py --checkpoint checkpoints/latest.pt --prompt "The"
