#!/usr/bin/env bash
#SBATCH --job-name=create_candidates
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --array=0-2
#SBATCH --output=jobs/logs/create_candidates_%A_%a.out
#SBATCH --error=jobs/logs/create_candidates_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60
export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"

JOB_START_TS=$(date +%s)
echo "========================================"
echo "JOB START: $(date)"
echo "========================================"

on_job_exit() {
  status=$?
  end_ts=$(date +%s)
  elapsed=$((end_ts - JOB_START_TS))
  echo "========================================"
  echo "JOB END:   $(date)"
  echo "EXIT CODE: ${status}"
  hours=$((elapsed / 3600))
  minutes=$(((elapsed % 3600) / 60))
  seconds=$((elapsed % 60))
  elapsed_human=$(printf '%02dh:%02dm:%02ds' "${hours}" "${minutes}" "${seconds}")
  echo "ELAPSED:  ${elapsed}s (${elapsed_human})"
  echo "========================================"
  exit "${status}"
}
trap on_job_exit EXIT

set -euo pipefail
export PYTHONUNBUFFERED=1

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
LOG_DIR="${CANDIDATE_LOG_DIR:-${ROOT}/jobs/logs}"
VLLM_LOG_DIR="${CANDIDATE_VLLM_LOG_DIR:-${LOG_DIR}}"
OUT_DIR="${CANDIDATE_OUT_DIR:-${ROOT}/preference_data/candidate_responses}"
PROMPTS="${CANDIDATE_PROMPTS:-${ROOT}/preference_data/prompts.jsonl}"
mkdir -p "${LOG_DIR}" "${VLLM_LOG_DIR}" "${OUT_DIR}"

MODELS=(
  "Qwen/Qwen3-8B-Base"
  "meta-llama/Llama-3.1-8B"
  "meta-llama/Llama-3.1-70B"
)
MODEL_NAMES=(
  "qwen3_8b_base"
  "llama3_1_8b"
  "llama3_1_70b"
)
TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if ! [[ "${TASK_ID}" =~ ^[0-9]+$ ]]; then
  echo "Invalid SLURM_ARRAY_TASK_ID=${TASK_ID}" >&2
  exit 1
fi
if (( TASK_ID < 0 || TASK_ID >= ${#MODELS[@]} )); then
  echo "No candidate model for array task ${TASK_ID}; expected 0..$((${#MODELS[@]} - 1))." >&2
  exit 1
fi
MODEL="${MODELS[TASK_ID]}"
MODEL_NAME="${MODEL_NAMES[TASK_ID]}"
OUT="${OUT_DIR}/${MODEL_NAME}.jsonl"

set +u
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  eval "$(conda shell.bash hook)"
fi
conda activate "${CONDA_ENV:-bad_data}"
set -u

cd "${ROOT}"

HOST="${CANDIDATE_HOST:-127.0.0.1}"
BASE_PORT="${CANDIDATE_BASE_PORT:-30000}"
ARRAY_JOB_ID="${SLURM_ARRAY_JOB_ID:-0}"
JOB_ID="${SLURM_JOB_ID:-0}"
DEFAULT_PORT=$(( BASE_PORT + ((JOB_ID + ARRAY_JOB_ID + TASK_ID) % 20000) ))
if ! PORT="$(python - "$HOST" "$DEFAULT_PORT" <<'PYPORT'
import socket
import sys

host = sys.argv[1]
start = int(sys.argv[2])
low, high = 20000, 59999
if start < low or start > high:
    start = low

def available(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
        return True

for port in range(start, high + 1):
    if available(port):
        print(port)
        raise SystemExit(0)
for port in range(low, start):
    if available(port):
        print(port)
        raise SystemExit(0)
raise SystemExit(1)
PYPORT
)"; then
  echo "Could not find an available vLLM port in [20000, 59999]." >&2
  exit 1
fi

RUN_MODE_ARGS=(--resume)
if [[ "${CANDIDATE_OVERWRITE:-0}" == "1" ]]; then
  RUN_MODE_ARGS=(--overwrite)
fi

TP_SIZE="${CANDIDATE_TENSOR_PARALLEL_SIZE:-1}"
if ! [[ "${TP_SIZE}" =~ ^[1-9][0-9]*$ ]]; then
  echo "CANDIDATE_TENSOR_PARALLEL_SIZE must be a positive integer" >&2
  exit 1
fi
GPUS_PER_SERVER="${CANDIDATE_GPUS_PER_SERVER:-${TP_SIZE}}"

VLLM_ARGS=(
  --vllm-arg=--gpu-memory-utilization
  --vllm-arg "${VLLM_GPU_MEMORY_UTILIZATION:-0.90}"
  --vllm-arg=--trust-remote-code
)
if [[ -n "${VLLM_DTYPE:-}" ]]; then
  VLLM_ARGS+=(--vllm-arg=--dtype --vllm-arg "${VLLM_DTYPE}")
fi
VLLM_ARGS+=(--vllm-arg=--max-model-len --vllm-arg "${VLLM_MAX_MODEL_LEN:-4096}")
if (( TP_SIZE > 1 )); then
  VLLM_ARGS+=(--vllm-arg=--tensor-parallel-size --vllm-arg "${TP_SIZE}")
fi
if [[ "${MODEL_NAME}" == "llama3_1_70b" ]]; then
  QUANTIZATION="${CANDIDATE_70B_QUANTIZATION:-bitsandbytes}"
  if [[ "${QUANTIZATION}" != "none" ]]; then
    VLLM_ARGS+=(--vllm-arg=--quantization --vllm-arg "${QUANTIZATION}")
    if [[ "${QUANTIZATION}" == "bitsandbytes" ]]; then
      VLLM_ARGS+=(--vllm-arg=--load-format --vllm-arg "${VLLM_LOAD_FORMAT:-bitsandbytes}")
    elif [[ -n "${VLLM_LOAD_FORMAT:-}" ]]; then
      VLLM_ARGS+=(--vllm-arg=--load-format --vllm-arg "${VLLM_LOAD_FORMAT}")
    fi
  fi
fi

if [[ -n "${CANDIDATE_EXTRA_VLLM_ARGS:-}" ]]; then
  read -r -a EXTRA_VLLM_ARGS <<< "${CANDIDATE_EXTRA_VLLM_ARGS}"
  for arg in "${EXTRA_VLLM_ARGS[@]}"; do
    VLLM_ARGS+=(--vllm-arg "${arg}")
  done
fi

echo "========================================"
echo "Preference candidate generation"
echo "Task:       ${TASK_ID}/${#MODELS[@]}"
echo "Model:      ${MODEL}"
echo "Model name: ${MODEL_NAME}"
echo "Prompts:    ${PROMPTS}"
echo "Output:     ${OUT}"
echo "Host:       ${HOST}"
echo "Port:       ${PORT}"
echo "Servers:    ${CANDIDATE_NUM_JOBS:-1}"
echo "TP size:    ${TP_SIZE}"
echo "GPUs/server:${GPUS_PER_SERVER}"
echo "========================================"

python -u preference_data/create_candidate_responses.py \
  --model "${MODEL}" \
  --model-name "${MODEL_NAME}" \
  --candidate-id-prefix "${MODEL_NAME}" \
  --prompts "${PROMPTS}" \
  --out "${OUT}" \
  --num-jobs "${CANDIDATE_NUM_JOBS:-1}" \
  --gpus-per-server "${GPUS_PER_SERVER}" \
  --samples-per-prompt "${CANDIDATE_SAMPLES_PER_PROMPT:-10}" \
  --temperature "${CANDIDATE_TEMPERATURE:-1.0}" \
  --top-p "${CANDIDATE_TOP_P:-1.0}" \
  --max-tokens "${CANDIDATE_MAX_TOKENS:-1024}" \
  --concurrency "${CANDIDATE_CONCURRENCY:-64}" \
  --server-timeout-seconds "${CANDIDATE_SERVER_TIMEOUT_SECONDS:-900}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --vllm-log-dir "${VLLM_LOG_DIR}" \
  "${VLLM_ARGS[@]}" \
  "${RUN_MODE_ARGS[@]}"
