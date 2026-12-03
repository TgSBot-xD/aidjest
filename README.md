# aidjest

Экспериментальный decoder-only Transformer для проверки полного цикла обучения с
нуля. Ветка `main` ориентирована на **Windows + AMD Radeon + DirectML** и проверена
на Radeon RX 6750 XT.

Конфигурация по умолчанию содержит `113 841 152` параметра: 28 слоёв,
`d_model=512`, 8 attention heads, контекст 512, RoPE, RMSNorm, GELU FFN и общий
вес token embedding / `lm_head`.

## Что исправлено для DirectML

- вычисления модели выполняются на `privateuseone:0` (DirectML), а не на CPU;
- используется явный causal attention: fused CUDA SDPA на DirectML недоступен;
- собственный `DMLAdamW` заменяет неподдерживаемый `aten::lerp` на эквивалентные
  `mul_` + `add_`, поэтому шаг оптимизатора не вызывает известный CPU-fallback;
- общий вес token embedding / `lm_head` повторно привязывается после переноса на
  DirectML: backend не создаёт лишнюю матрицу на 25 731 584 параметра;
- validation и генерация используют `torch.no_grad()`: более строгий
  `inference_mode()` несовместим с version counters DirectML;
- обучение идёт в FP32: CUDA AMP и `torch.cuda.*` не вызываются;
- activation checkpointing реально включён и уменьшает расход памяти;
- checkpoint сначала записывается в `*.pt.tmp`, а затем атомарно публикуется;
  старые файлы удаляются до записи, а свободное место проверяется заранее;
- `latest.pt` создаётся как NTFS hard link, а при невозможности — как копия;
  права администратора для Windows symlink не нужны;
- sampling при генерации выполняется на CPU, но forward модели остаётся на GPU.

Проверенная комбинация окружения:

```text
Windows
Python 3.12
torch 2.4.1+cu121
torch-directml 0.2.5.dev240914
device privateuseone:0
```

Суффикс `+cu121` в имени установленного PyTorch не означает, что AMD-карта
использует CUDA: размещение тензоров на `privateuseone:0` передаёт вычисления
backend-у DirectML. Не обновляйте `torch` отдельно от `torch-directml`: плагин
привязан к совместимой версии PyTorch.

## Установка на Windows

```powershell
git clone https://github.com/TgSBot-xD/aidjest.git
Set-Location aidjest

py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --timeout 3000 --retries 10 -r requirements.txt
```

Проверка DirectML:

```powershell
python -c "import torch, torch_directml; d=torch_directml.device(); x=torch.ones(4, device=d); print(d, x)"
```

Ожидаемое устройство: `privateuseone:0`.

## Быстрый запуск

Полный сценарий установки, WikiText-2, одной эпохи и генерации:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\quickstart.ps1
```

Если Hugging Face недоступен, подготовьте обычный UTF-8 текстовый файл и выполните:

```powershell
python scripts\download_dataset.py --dataset C:\path\to\text.txt --output data
```

Для WikiText вручную:

```powershell
python scripts\download_dataset.py --dataset wikitext_2 --output data
# или более крупный набор:
python scripts\download_dataset.py --dataset wikitext_103 --output data
```

Скрипт создаёт `train.bin` и `val.bin` с разбиением 90/10. Загрузчик проверяет
magic-заголовок, число токенов и фактическую длину payload.

## Обучение

Сначала рекомендуется короткая проверка всей цепочки:

```powershell
python train.py --batch_size 1 --seq_len 64 --epochs 1 --max_steps 100 --logging_steps 10 --save_steps 100
```

Затем запуск с контекстом 512:

```powershell
python train.py --batch_size 1 --seq_len 512 --epochs 1 --lr 3e-4
```

Основные параметры:

| Параметр | По умолчанию | Описание |
|---|---:|---|
| `device` | `directml` | `directml`, `cuda`, `cpu` или `auto` |
| `precision` | `fp32` | DirectML требует `fp32` |
| `batch_size` | 1 | Размер batch; безопасный старт для 12 GiB |
| `seq_len` | 512 | Длина input и target |
| `epochs` | 3 | Количество эпох |
| `max_steps` | 0 | Лимит шагов; `0` — весь объём указанных эпох |
| `lr` | `3e-4` | Максимальный learning rate |
| `warmup_ratio` | 0.1 | Доля linear warmup |
| `weight_decay` | 0.1 | Decoupled weight decay |
| `max_grad_norm` | 1.0 | Gradient clipping; `<=0` отключает |
| `logging_steps` | 50 | Интервал логирования |
| `save_steps` | 500 | Интервал validation/checkpoint |
| `validation_batches` | 50 | Батчи периодической validation; `0` — все |
| `keep_checkpoints` | 2 | Число сохраняемых `step_*.pt` |

`dropout=0` выбран намеренно: PyTorch checkpointing не умеет корректно сохранять
RNG-состояние DirectML при пересчёте activations. Если на DirectML включить dropout,
код завершится с явной ошибкой вместо незаметно неверных градиентов.

При `max_steps > 0` финальная validation также ограничена значением
`validation_batches`; это не позволяет короткому smoke-тесту перейти в многочасовую
проверку полного validation-набора. При обычном полном обучении (`max_steps=0`) в
конце проверяется весь validation split.

## Генерация

```powershell
python generate.py --checkpoint checkpoints\latest.pt --prompt "The quick brown fox"
```

Архитектура берётся из checkpoint, веса загружаются строго, а рабочий контекст
ограничивается `max_seq_len`. Доступны `max_new_tokens`, `temperature` и `top_p`.
KV cache пока не реализован, поэтому генерация демонстрационная и небыстрая.

## Тесты

```powershell
python -m unittest discover -s tests -v
```

Тесты проверяют формат данных, input/target chunks, точный подсчёт параметров,
forward/backward, RoPE, learned positions, checkpointing, top-p mapping,
checkpoint retention и математическое соответствие `DMLAdamW` стандартному AdamW.

## Ограничения

- DirectML не равен ROCm/CUDA по полноте операторов и производительности;
- скорость полного обучения 114M-модели на RX 6750 XT заранее не гарантируется;
- телеметрия занятой VRAM через `torch.cuda` для DirectML недоступна;
- resume обучения из checkpoint пока не реализован, хотя optimizer state сохраняется.
