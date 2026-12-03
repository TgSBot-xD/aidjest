# aidjest

Небольшой проект для проверки обучения decoder-only Transformer с нуля на NVIDIA GPU.
Конфигурация по умолчанию содержит около 114 млн параметров и использует CUDA, BF16,
activation checkpointing и fused scaled dot-product attention PyTorch.

## Архитектура

- decoder-only Transformer с pre-norm RMSNorm;
- 28 слоёв, `d_model=512`, 8 attention heads;
- RoPE либо обучаемые position embeddings при `rope=False`;
- causal SDPA с автоматическим выбором доступного CUDA kernel;
- GELU FFN и weight tying между token embedding и `lm_head`;
- GPT-2 BPE, словарь 50 257 токенов;
- максимальный контекст 512 токенов.

Точное число параметров для конфигурации по умолчанию: `113,841,152`.

## Установка

```bash
git clone https://github.com/TgSBot-xD/aidjest.git
cd aidjest
git switch CUDA

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Сначала установите подходящий CUDA wheel PyTorch. Например, для локальных wheel-файлов:

```bash
python -m pip install ./wheels/torch-*.whl
```

Затем установите остальные зависимости:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` не требует `torchvision` или `accelerate`: проект их не использует.

## Быстрый эксперимент

```bash
bash scripts/quickstart.sh
```

Скрипт загружает WikiText-2, запускает одну эпоху с batch size 8 и затем генерирует
пример из финального checkpoint.

## Подготовка данных

Небольшой набор для проверки кода:

```bash
python scripts/download_dataset.py --dataset wikitext_2 --output data
```

Более крупный набор:

```bash
python scripts/download_dataset.py --dataset wikitext_103 --output data
```

Локальный UTF-8 файл также поддерживается:

```bash
python scripts/download_dataset.py --dataset /path/to/text.txt --output data
```

Скрипт создаёт `train.bin` и `val.bin` с разбиением 90/10. Формат содержит magic
`BINT`, число токенов и little-endian `uint16` token IDs. Загрузчик проверяет длину
payload по заголовку.

## Обучение

```bash
python train.py
```

Для первого запуска на GPU с 12 GiB VRAM рекомендуется:

```bash
python train.py \
  --batch_size 8 \
  --epochs 1 \
  --lr 3e-4 \
  --logging_steps 10
```

Основные параметры:

| Параметр | По умолчанию | Описание |
|---|---:|---|
| `batch_size` | 8 | Размер GPU batch |
| `seq_len` | 512 | Число input/target токенов в примере |
| `epochs` | 3 | Количество эпох |
| `lr` | `3e-4` | Максимальный learning rate |
| `warmup_ratio` | 0.1 | Доля linear warmup |
| `weight_decay` | 0.1 | AdamW weight decay |
| `max_grad_norm` | 1.0 | Gradient clipping; `<=0` отключает |
| `precision` | `bf16` | `bf16`, `fp16` или `fp32` |
| `logging_steps` | 50 | Интервал логирования |
| `save_steps` | 500 | Интервал validation/checkpoint |
| `validation_batches` | 50 | Батчи периодической validation; `0` — все |
| `keep_checkpoints` | 2 | Число сохраняемых `step_*.pt` файлов |

В конце обучения всегда выполняется полная validation. `latest.pt` является симлинком
на последний checkpoint. Перед новой записью код сохраняет последний рабочий файл и
удаляет лишние старые checkpoints, затем проверяет свободное место. Новый checkpoint
сначала записывается в `*.pt.tmp` и публикуется атомарным переименованием, поэтому
оборванная запись не выглядит как готовый `.pt`. После успешного сохранения остаётся
не более `keep_checkpoints` файлов.

Лог содержит loss, learning rate, tokens/sec и пиковое выделение VRAM. При FP16
используется `GradScaler`; BF16 работает без scaling.

### Если диск уже заполнен checkpoints

Остановите обучение и сохраните файл, на который указывает `latest.pt`, удалив только
остальные checkpoints:

```bash
cd /root/aidjest
set -euo pipefail
latest_target="$(readlink -f -- checkpoints/latest.pt)"
test -f "$latest_target"
echo "Keeping: $latest_target"
find checkpoints -maxdepth 1 -type f -name 'step_*.pt' \
  ! -samefile "$latest_target" -print -delete
find checkpoints -maxdepth 1 -type f -name 'step_*.pt.tmp' -print -delete
df -h .
```

Если `test -f` завершился ошибкой, не запускайте `find`: сначала вручную выберите
последний заведомо исправный checkpoint. Файл, во время записи которого появилась
ошибка `No space left on device`, нельзя считать исправным.

## Генерация

```bash
python generate.py \
  --checkpoint checkpoints/latest.pt \
  --prompt "The quick brown fox"
```

Генератор берёт архитектуру модели из сохранённого `Config`, строго загружает все веса,
проверяет словарь и ограничивает рабочий контекст значением `max_seq_len`. Поддерживаются:

| Параметр | По умолчанию |
|---|---:|
| `max_new_tokens` | 100 |
| `temperature` | 0.8 |
| `top_p` | 0.9 |

Генерация останавливается при EOS. KV cache не реализован, поэтому каждый следующий
токен пересчитывает текущий контекст — для демонстрационного проекта это допустимо.

## Checkpoint

Checkpoint содержит:

```python
{
    "step": int,
    "loss": float,
    "model_state": state_dict,
    "optimizer_state": state_dict,
    "config": Config,
}
```

Возобновление обучения из checkpoint пока не реализовано; optimizer state сохраняется
для будущего добавления resume.

## Тесты

```bash
python -m unittest discover -s tests -v
```

Тесты проверяют бинарный формат, формирование input/target chunks, подсчёт параметров,
RoPE и learned positions, activation checkpointing, ограничение контекста, top-p mapping
и удаление старых checkpoint-файлов.

