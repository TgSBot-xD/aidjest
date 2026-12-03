# aidjest

Обучение Decoder-only Transformer модели (~114M параметров) с нуля на NVIDIA GPU (CUDA).

## Архитектура

- Decoder-only Transformer (GPT-style) с RMSNorm и RoPE
- ~114M параметров (28 слоёв)
- `d_model=512`, 28 слоёв, 8 attention heads
- Rotary Positional Embeddings (RoPE)
- Byte-Level BPE-токенизатор (tiktoken, gpt2, vocab=50257)
- Weight tying между embedding и lm_head
- GELU-активация в FFN, causal masked attention

## Структура проекта

```
aidjest/
├── config.py          # Конфигурация (модель, данные, обучение, генерация)
├── train.py           # Скрипт обучения с AMP и чекпоинтами
├── generate.py        # Генерация текста из обученной модели
├── requirements.txt   # Зависимости
├── scripts/
│   ├── download_dataset.py  # Скачивание и токенизация датасетов
│   └── quickstart.sh         # Быстрый старт
├── model/
│   └── model.py       # Transformer, Attention, RMSNorm, RoPE, FFN
├── data/
│   └── dataset.py     # Токенизатор, загрузка и чанки данных
├── checkpoints/       # Чекпоинты (step_XXXXXX_loss_XXXX.pt)
└── data/              # Токенизированные данные (.bin)
```

## Установка

```bash
cd aidjest
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

CUDA-версия PyTorch (рекомендуется для NVIDIA GPU):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

## Подготовка данных

Скачать и токенизировать встроенный датасет:

```bash
python scripts/download_dataset.py --dataset wikitext_2 --output data
```

Доступные датасеты:

| Имя | Описание | Размер |
|-----|----------|--------|
| `wikitext_2` | Wikipedia, быстрый старт | ~2M токенов |
| `wikitext_103` | Wikipedia, полный | ~103M токенов |
| `enron` | Корпус email | ~1M токенов |

Или использовать свой файл:

```bash
python scripts/download_dataset.py --dataset /path/to/text.txt --output data
```

Скрипт автоматически скачает архив, извлечёт его, токенизирует через GPT-2 BPE и сохранит в бинарный формат с разбиением 90/10 train/val.

## Обучение

```bash
python train.py
```

Переопределение параметров через CLI (используется [Fire](https://github.com/google/python-fire)):

```bash
python train.py --batch_size 16 --seq_len 512 --epochs 3 --lr 1e-3
```

Доступные аргументы:

| Параметр | По умолчанию | Описание |
|----------|-------------|----------|
| `batch_size` | 16 | Размер батча на GPU |
| `seq_len` | 512 | Длина последовательности |
| `epochs` | 3 | Количество эпох |
| `lr` | 0.003 | Начальная learning rate |
| `warmup_ratio` | 0.1 | Пропорция linear warmup |
| `weight_decay` | 0.1 | Weight decay (AdamW) |
| `precision` | bf16 | bf16 / fp16 / fp32 |
| `device` | cuda | cuda (CUDA) / cpu |

Во время обучения:
- Логирование каждые 50 шагов (loss, LR, tokens/sec)
- Чекпоинты сохраняются каждые 500 шагов
- Валидация и автосохранение лучшего чекпоинта

## Генерация

```bash
python generate.py --checkpoint checkpoints/latest.pt --prompt "The quick brown fox"
```

Параметры генерации:

| Параметр | По умолчанию | Описание |
|----------|-------------|----------|
| `max_new_tokens` | 100 | Максимум новых токенов |
| `temperature` | 0.8 | Температура выборки |
| `top_p` | 0.9 | Nucleus sampling порог |

## Конфигурация модели

Основные параметры в `config.py`:

```python
ModelConfig(
    vocab_size=50257,     # GPT-2 BPE tokenizer
    d_model=512,          # Hidden size
    n_heads=8,            # Attention heads
    n_layers=28,          # Transformer blocks
    max_seq_len=512,      # Максимальная длина контекста
    ff_mult=4,            # FFN expansion ratio
    dropout=0.1,          # Dropout rate
    rope=True,            # Rotary embeddings
)
```

Расчёт параметров (RoPE, без positional embedding):

```
embeddings:  50257 × 512         =    25,731,584
per layer:   4×512² + 2×4×512² + 4×512 = 3,147,776
total:       25,731,584 + 28×3,147,776 = 113,869,312 (~114M)
```

## Системные требования

- **GPU:** NVIDIA L40S (12 GB VRAM) или совместимая с CUDA 7.5+
- **RAM:** 32 GB
- **Python:** 3.10+
- **PyTorch:** 2.4+ (CUDA 12.6)
- **BF16:** рекомендуется (нативная поддержка на Ada Lovelace / Hopper)

CPU-режим доступен автоматически при отсутствии CUDA.

## Формат чекпоинтов

Чекпоинты сохраняются как `step_XXXXXX_loss_XXXX.pt` и содержат:

```python
{
    "step": int,
    "loss": float,
    "model_state": state_dict,
    "optimizer_state": state_dict,
    "config": Config,
}
```

Ссылка `checkpoints/latest.pt` всегда указывает на последний сохранённый чекпоинт.
