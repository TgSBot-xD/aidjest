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
| `resume_from` | `""` | Доверенный checkpoint для продолжения; пустая строка начинает с нуля |
| `batch_size` | 8 | Размер GPU batch |
| `seq_len` | 512 | Число input/target токенов в примере |
| `epochs` | 3 | Количество эпох |
| `max_steps` | 0 | Максимум optimizer steps за текущий запуск; `0` — без ограничения |
| `max_time_hours` | 0 | Ограничение времени текущего запуска; `0` — без ограничения |
| `lr` | `3e-4` | Максимальный learning rate |
| `warmup_ratio` | 0.1 | Доля linear warmup |
| `weight_decay` | 0.1 | AdamW weight decay |
| `max_grad_norm` | 1.0 | Gradient clipping; `<=0` отключает |
| `precision` | `bf16` | `bf16`, `fp16` или `fp32` |
| `logging_steps` | 50 | Интервал логирования |
| `save_steps` | 500 | Интервал validation/checkpoint |
| `validation_batches` | 50 | Батчи периодической validation; `0` — все |
| `keep_checkpoints` | 2 | Число сохраняемых `step_*.pt` файлов |
| `early_stopping_patience` | 0 | Остановиться после N validation без улучшения; `0` отключает |
| `early_stopping_min_delta` | 0 | Минимальное уменьшение val loss для нового лучшего результата |

При обычном полном запуске в конце выполняется полная validation. Для ограниченного,
возобновлённого или early-stopping запуска используется `validation_batches`, чтобы
завершение не занимало непредсказуемо долгое время. `latest.pt` является симлинком на
последний checkpoint. Перед новой записью код сохраняет последний рабочий файл и
удаляет лишние старые checkpoints, затем проверяет свободное место. Новый checkpoint
сначала записывается в `*.pt.tmp` и публикуется атомарным переименованием, поэтому
оборванная запись не выглядит как готовый `.pt`. После успешного сохранения остаётся
не более `keep_checkpoints` файлов.

Лучший результат текущего запуска публикуется как `best.pt`. На Linux это hard link,
поэтому он продолжает работать после удаления старого `step_*.pt` и не занимает место
повторно. Если hard links недоступны, используется обычная копия.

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
| `device` | `auto` (`cuda` → `directml` → `cpu`) |

На Windows с установленным `torch-directml` можно явно выбрать Radeon/DirectML:

```powershell
python generate.py `
  --checkpoint checkpoints-208m/best-inference.pt `
  --device directml `
  --prompt "Once upon a time" `
  --max_new_tokens 200 `
  --temperature 0.8 `
  --top_p 0.9
```

Transformer при этом исполняется на GPU. Nucleus sampling переносит только одну строку
logits на CPU, чтобы не зависеть от поддержки `sort`, `cumsum` и `multinomial` в
конкретной версии DirectML.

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

### Возобновление обучения

Продолжить обучение можно только из собственного доверенного checkpoint проекта:

```bash
python train.py \
  --resume_from checkpoints/latest.pt \
  --output_dir checkpoints-continued \
  --batch_size 16 \
  --epochs 17 \
  --max_steps 210000 \
  --max_time_hours 9.5 \
  --lr 1e-4 \
  --save_steps 5000
```

Загружаются веса модели и состояния AdamW. Значение `step` продолжается с сохранённого
checkpoint, но для нового запуска создаётся новый warmup/cosine schedule с указанным
`lr`. `max_steps` означает число дополнительных steps именно в текущем запуске.
Архитектура checkpoint должна совпадать с текущей конфигурацией.

Для готового ограниченного ночного запуска CUDA-версии:

```bash
nohup bash scripts/night_run.sh >/dev/null 2>&1 &
cat night-training.status
```

Скрипт продолжает `checkpoints/latest.pt` не более 9,5 часа с проверенным на
L40S-12Q `batch_size=16`, пишет лог в `night-training.log`, хранит результаты
отдельно в `checkpoints-night/` и применяет раннюю остановку. Исходные checkpoints
не изменяются.

### Новый запуск на 208 млн параметров и расширенном датасете

Если нужен отдельный более крупный эксперимент, а не продолжение checkpoint на
113,8 млн параметров, датасет сначала подготавливается на компьютере с рабочим
доступом к Hugging Face.

На Windows из PowerShell, в CUDA-ветке проекта и с уже существующим
`data/train.bin` WikiText:

```powershell
python scripts/prepare_large_dataset.py `
  --output data-large `
  --prefix_train data/train.bin `
  --max_train_tokens 700000000 `
  --max_val_tokens 25000000
```

Получатся `data-large/train.bin`, `data-large/val.bin` и
`data-large/dataset.json`. Если интерфейс позволяет передать файл размером около
1–1,5 ГиБ, эти три файла можно сразу загрузить в `/root/aidjest/data-large/`.

Если размер одного загружаемого файла ограничен, разделить набор на части по 400 МиБ:

```powershell
python scripts/transfer_large_dataset.py pack `
  --source data-large `
  --output dataset-upload `
  --part_size_mb 400
```

На VDS нужно создать `/root/aidjest/dataset-upload/`, загрузить туда все части и
`transfer.json`, затем собрать их одной короткой командой:

```bash
cd /root/aidjest
python scripts/transfer_large_dataset.py unpack \
  --source dataset-upload \
  --output data-large
```

Скрипт проверяет SHA-256 каждой части и итоговых файлов. Повреждённый или не полностью
загруженный набор не публикуется как готовый.

После передачи запустить обучение:

```bash
nohup bash scripts/scale_run.sh >/dev/null 2>&1 &
cat scale-training.status
tail -f scale-training.log
```

Подготовка на ПК потоково добавляет TinyStories к существующему WikiText
`data/train.bin`, не сохраняя полный сырой текст. Максимальный размер — 700 млн
train-токенов. Validation содержит только TinyStories и ограничен 25 млн токенов,
поэтому ранняя остановка измеряет качество нового целевого домена. VDS больше не
обращается к Hugging Face: перед запуском он только проверяет структуру, размеры и
SHA-256 файлов в `data-large/`.

Затем сценарий проверяет реальным optimizer step, помещается ли модель в VRAM,
выбирает batch 8 либо 4 и с нуля обучает конфигурацию `24 × 768`, 12 attention heads,
`208,504,320` параметров. Checkpoints сохраняются отдельно в `checkpoints-208m/`,
поэтому исходная модель и её данные не изменяются. Лимит 7,5 часа теперь почти
полностью относится к серверным проверкам и GPU-обучению. Для другого лимита можно
задать, например, `RUN_HOURS=6.5` перед командой запуска.

Увеличенная архитектура несовместима со checkpoint модели на 113,8 млн параметров и
не использует `--resume_from`.

## Тесты

```bash
python -m unittest discover -s tests -v
```

Тесты проверяют бинарный формат, формирование input/target chunks, подсчёт параметров,
RoPE и learned positions, activation checkpointing, ограничение контекста, top-p mapping
и удаление старых checkpoint-файлов.

