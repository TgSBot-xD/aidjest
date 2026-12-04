#!/usr/bin/env bash

# Train a fresh ~208M model from a locally prepared and transferred dataset.
# Start it with: nohup bash scripts/scale_run.sh >/dev/null 2>&1 &

set -Eeuo pipefail
umask 022

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_PATH="${PROJECT_DIR}/scale-training.log"
STATUS_PATH="${PROJECT_DIR}/scale-training.status"
DATA_DIR="${SCALE_DATA_DIR:-${PROJECT_DIR}/data-large}"
OUTPUT_DIR="${SCALE_OUTPUT_DIR:-${PROJECT_DIR}/checkpoints-208m}"
RUN_HOURS="${RUN_HOURS:-7.5}"
START_EPOCH="$(date +%s)"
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

TOTAL_SECONDS="$("${PYTHON}" - "${RUN_HOURS}" <<'PY'
import sys

hours = float(sys.argv[1])
if not 1.0 <= hours <= 24.0:
    raise SystemExit("RUN_HOURS must be between 1 and 24")
print(int(hours * 3600))
PY
)"
DEADLINE_EPOCH=$((START_EPOCH + TOTAL_SECONDS))

if find "${OUTPUT_DIR}" -maxdepth 1 -type f -name 'step_*.pt' -print -quit 2>/dev/null | grep -q .; then
  printf 'ERROR: %s already contains checkpoints; choose SCALE_OUTPUT_DIR.\n' "${OUTPUT_DIR}" >&2
  exit 1
fi

available_kb="$(df -Pk "${PROJECT_DIR}" | awk 'NR == 2 {print $4}')"
if [[ ! "${available_kb}" =~ ^[0-9]+$ ]] || (( available_kb < 20 * 1024 * 1024 )); then
  printf 'ERROR: At least 20 GiB of free disk space is required.\n' >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  printf 'ERROR: nvidia-smi is unavailable.\n' >&2
  exit 1
fi

compute_pids="$(
  nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null \
    | sed '/^[[:space:]]*$/d' \
    || true
)"
if [[ -n "${compute_pids}" ]]; then
  printf 'ERROR: The GPU is already used by process(es): %s\n' "${compute_pids}" >&2
  exit 1
fi

mkdir -p "${DATA_DIR}" "${OUTPUT_DIR}"

printf '=== SCALED TRAINING ===\n'
printf 'Timestamp: '
date --iso-8601=seconds 2>/dev/null || date
printf 'Commit: %s\n' "$(git rev-parse --short HEAD 2>/dev/null || printf 'unknown')"
printf 'Total wall-clock budget: %s hours\n' "${RUN_HOURS}"
printf 'Data directory: %s\n' "${DATA_DIR}"
printf 'Output directory: %s\n' "${OUTPUT_DIR}"
df -h "${PROJECT_DIR}"
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version --format=csv,noheader

printf '\n=== TESTS ===\n'
"${PYTHON}" -m unittest discover -s tests -v

export OMP_NUM_THREADS="4"

printf '\n=== TRANSFERRED DATASET ===\n'
"${PYTHON}" -u scripts/validate_large_dataset.py --data_dir "${DATA_DIR}"

printf '\n=== VRAM PROBE ===\n'
BATCH_SIZE=0
for candidate in 16 8 4; do
  if "${PYTHON}" -u scripts/probe_model_memory.py \
    --d_model 768 \
    --n_heads 12 \
    --n_layers 24 \
    --seq_len 512 \
    --batch_size "${candidate}" \
    --precision bf16; then
    BATCH_SIZE="${candidate}"
    break
  else
    probe_status=$?
    if (( probe_status != 2 && probe_status != 3 )); then
      printf 'ERROR: CUDA probe failed with a driver/runtime error (exit=%s).\n' \
        "${probe_status}" >&2
      exit "${probe_status}"
    fi
  fi
done
if (( BATCH_SIZE == 0 )); then
  printf 'ERROR: The 208M model did not fit within the safe VRAM limit.\n' >&2
  exit 1
fi

# The measured 208M throughput is far below the earlier 114M run. Plan a
# schedule that can substantially decay within the rented time window while
# preserving the same token budget if the probe selects batch 4.
MAX_STEPS=$((55000 * 8 / BATCH_SIZE))
LOGGING_STEPS=$((100 * 8 / BATCH_SIZE))
SAVE_STEPS=$((5000 * 8 / BATCH_SIZE))

# Reserve 15 minutes for final validation, checkpoint serialization and generation.
remaining_seconds=$((DEADLINE_EPOCH - $(date +%s) - 900))
if (( remaining_seconds < 3600 )); then
  printf 'ERROR: Less than one training hour remains after preflight checks.\n' >&2
  exit 1
fi
TRAIN_HOURS="$("${PYTHON}" - "${remaining_seconds}" <<'PY'
import sys
print(f"{int(sys.argv[1]) / 3600:.4f}")
PY
)"

printf '\n=== TRAINING ===\n'
printf 'Selected batch size: %s\n' "${BATCH_SIZE}"
printf 'Maximum optimizer steps: %s\n' "${MAX_STEPS}"
printf 'Training time limit: %s hours\n' "${TRAIN_HOURS}"
"${PYTHON}" -u train.py \
  --data_dir "${DATA_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --d_model 768 \
  --n_heads 12 \
  --n_layers 24 \
  --max_seq_len 512 \
  --batch_size "${BATCH_SIZE}" \
  --seq_len 512 \
  --epochs 3 \
  --max_steps "${MAX_STEPS}" \
  --max_time_hours "${TRAIN_HOURS}" \
  --lr 2e-4 \
  --warmup_ratio 0.02 \
  --precision bf16 \
  --logging_steps "${LOGGING_STEPS}" \
  --save_steps "${SAVE_STEPS}" \
  --validation_batches 100 \
  --keep_checkpoints 2 \
  --early_stopping_patience 3 \
  --early_stopping_min_delta 0.005 \
  --seed 44

BEST_CHECKPOINT="${OUTPUT_DIR}/best.pt"
if [[ ! -f "${BEST_CHECKPOINT}" ]]; then
  printf 'ERROR: Training ended without a best checkpoint.\n' >&2
  exit 1
fi

printf '\n=== STORY SAMPLE ===\n'
if ! "${PYTHON}" -u generate.py \
  --checkpoint "${BEST_CHECKPOINT}" \
  --prompt "Once upon a time, a young inventor found a mysterious machine" \
  --max_new_tokens 200 \
  --temperature 0.8 \
  --top_p 0.9; then
  printf 'WARNING: Training succeeded, but sample generation failed.\n' >&2
fi

printf '\n=== FINAL STATE ===\n'
df -h "${PROJECT_DIR}"
ls -lh "${OUTPUT_DIR}"
printf 'Scaled run completed successfully.\n'
