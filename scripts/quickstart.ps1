$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ProjectRoot
$Python = Join-Path $ProjectRoot "venv\Scripts\python.exe"

Write-Host "=== aidjest: установка ==="
if (-not (Test-Path $Python)) {
    py -3.12 -m venv venv
}
& $Python -m pip install --upgrade pip
& $Python -m pip install --timeout 3000 --retries 10 -r requirements.txt

Write-Host "`n=== aidjest: проверка DirectML ==="
& $Python -c "import torch, torch_directml; d=torch_directml.device(); x=torch.ones(4, device=d); print('device:', d, 'tensor:', x)"

Write-Host "`n=== aidjest: подготовка WikiText-2 ==="
& $Python scripts\download_dataset.py --dataset wikitext_2 --output data

Write-Host "`n=== aidjest: короткое обучение ==="
& $Python train.py --batch_size 1 --seq_len 64 --epochs 1 --max_steps 100 --lr 3e-4 --logging_steps 10 --save_steps 100

Write-Host "`n=== aidjest: генерация ==="
& $Python generate.py --checkpoint checkpoints\latest.pt --prompt "The"
