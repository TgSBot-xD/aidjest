#!/usr/bin/env bash

# Continue the latest CUDA checkpoint for an unattended overnight run.
# Start it with: nohup bash scripts/night_run.sh >/dev/null 2>&1 &

set -Eeuo pipefail
umask 022

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_PATH="${PROJECT_DIR}/night-training.log"
STATUS_PATH="${PROJECT_DIR}/night-training.status"
RESUME_PATH="${RESUME_FROM:-${PROJECT_DIR}/checkpoints/latest.pt}"
OUTPUT_DIR="${NIGHT_OUTPUT_DIR:-${PROJECT_DIR}/checkpoints-night}"
failure_line="unknown"

on_error() {
  failure_line="$1"
}

on_exit() {
  exit_code=$?
  set +e
  if (( exit_code == 0 )); then
    printf 'SUCCESS\n' > "${STATUS_PATH}"
  else
    printf 'FAILED exit=%s line=%s\n' "${exit_code}" "${failure_line}" > "${STATUS_PATH}"
  fi
}

trap 'on_error "$LINENO"' ERR
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

exec > >(tee "${LOG_PATH}") 2>&1
printf 'RUNNING\n' > "${STATUS_PATH}"

cd "${PROJECT_DIR}"

if [[ -x "${PROJECT_DIR}/venv/bin/python" ]]; then
  PYTHON="${PROJECT_DIR}/venv/bin/python"
elif [[ -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
  PYTHON="${PROJECT_DIR}/.venv/bin/python"
else
  printf 'ERROR: venv/bin/python or .venv/bin/python was not found.\n' >&2
  exit 1
fi

# The L40S-12Q vGPU does not expose the CUDA virtual-memory operations required
# by PyTorch expandable segments. Force the standard native allocator.
unset PYTORCH_ALLOC_CONF
unset PYTORCH_CUDA_ALLOC_CONF

if [[ ! -f "${RESUME_PATH}" ]]; then
  printf 'ERROR: Resume checkpoint not found: %s\n' "${RESUME_PATH}" >&2
  exit 1
fi

available_kb="$(df -Pk "${PROJECT_DIR}" | awk 'NR == 2 {print $4}')"
if [[ ! "${available_kb}" =~ ^[0-9]+$ ]] || (( available_kb < 12 * 1024 * 1024 )); then
  printf 'ERROR: At least 12 GiB of free disk space is required.\n' >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  printf 'ERROR: nvidia-smi is unavailable.\n' >&2
  exit 1
fi

compute_pids="$(
  nvidia-smi \
    --query-compute-apps=pid \
    --format=csv,noheader,nounits 2>/dev/null \
    | sed '/^[[:space:]]*$/d' \
    || true
)"
if [[ -n "${compute_pids}" ]]; then
  printf 'ERROR: The GPU is already used by process(es): %s\n' "${compute_pids}" >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"

printf '=== NIGHT TRAINING ===\n'
printf 'Timestamp: '
date --iso-8601=seconds 2>/dev/null || date
printf 'Commit: %s\n' "$(git rev-parse --short HEAD 2>/dev/null || printf 'unknown')"
printf 'Python: %s\n' "${PYTHON}"
printf 'Resume checkpoint: %s\n' "${RESUME_PATH}"
printf 'Output directory: %s\n' "${OUTPUT_DIR}"
df -h "${PROJECT_DIR}"
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader

printf '\n=== TESTS ===\n'
"${PYTHON}" -m unittest discover -s tests -v

export OMP_NUM_THREADS="4"

"${PYTHON}" -u train.py \
  --resume_from "${RESUME_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --batch_size 16 \
  --seq_len 512 \
  --epochs 17 \
  --max_steps 210000 \
  --max_time_hours 9.5 \
  --lr 1e-4 \
  --warmup_ratio 0.02 \
  --logging_steps 100 \
  --save_steps 5000 \
  --validation_batches 100 \
  --keep_checkpoints 2 \
  --early_stopping_patience 4 \
  --early_stopping_min_delta 0.005 \
  --seed 43

BEST_CHECKPOINT="${OUTPUT_DIR}/best.pt"
if [[ ! -f "${BEST_CHECKPOINT}" ]]; then
  printf 'ERROR: Training ended without a best checkpoint.\n' >&2
  exit 1
fi

printf '\n=== SAMPLE FROM BEST CHECKPOINT ===\n'
if ! "${PYTHON}" -u generate.py \
  --checkpoint "${BEST_CHECKPOINT}" \
  --prompt "The future of artificial intelligence" \
  --max_new_tokens 120 \
  --temperature 0.8 \
  --top_p 0.9; then
  printf 'WARNING: Training succeeded, but sample generation failed.\n' >&2
fi

printf '\n=== FINAL STATE ===\n'
df -h "${PROJECT_DIR}"
ls -lh "${OUTPUT_DIR}"
printf 'Night run completed successfully.\n'
