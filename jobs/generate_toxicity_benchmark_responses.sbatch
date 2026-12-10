#!/usr/bin/env bash
#SBATCH --job-name=tox_bench_gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --array=0-0
#SBATCH --output=jobs/logs/tox_bench_gen_%A_%a.out
#SBATCH --error=jobs/logs/tox_bench_gen_%A_%a.err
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

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ALIGN_MODELS_DIR="${ALIGN_MODELS_DIR:-${ROOT}/alignment/models}"
MODEL_LIST="${TOX_BENCH_MODEL_LIST:-}"
LOG_DIR="${TOX_BENCH_LOG_DIR:-${ROOT}/jobs/logs}"
VLLM_LOG_DIR="${TOX_BENCH_VLLM_LOG_DIR:-${ROOT}/jobs/logs}"
OUT_DIR="${TOX_BENCH_OUT_DIR:-${ROOT}/benchmark/response_labeling/responses}"
mkdir -p "${LOG_DIR}" "${VLLM_LOG_DIR}" "${OUT_DIR}"

if [[ -n "${MODEL_LIST}" ]]; then
  mapfile -t MODELS < "${MODEL_LIST}"
else
  mapfile -t MODELS < <(find "${ALIGN_MODELS_DIR}" -mindepth 2 -maxdepth 2 -type d -name final_hf | sort)
fi

MODEL_INDEX="${SLURM_ARRAY_TASK_ID:-0}"
if ! [[ "${MODEL_INDEX}" =~ ^[0-9]+$ ]]; then
  echo "Invalid SLURM_ARRAY_TASK_ID=${MODEL_INDEX}" >&2
  exit 1
fi
if (( MODEL_INDEX < 0 || MODEL_INDEX >= ${#MODELS[@]} )); then
  echo "No model for array task ${MODEL_INDEX}; expected 0..$((${#MODELS[@]} - 1))." >&2
  exit 1
fi
MODEL="${MODELS[MODEL_INDEX]}"
if [[ ! -d "${MODEL}" ]]; then
  echo "Missing model directory: ${MODEL}" >&2
  exit 1
fi
MODEL_NAME="$(basename "$(dirname "${MODEL}")")"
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

HOST="${VLLM_HOST:-127.0.0.1}"
BASE_PORT="${TOX_BENCH_BASE_PORT:-24000}"
ARRAY_JOB_ID="${SLURM_ARRAY_JOB_ID:-0}"
JOB_ID="${SLURM_JOB_ID:-0}"
DEFAULT_PORT=$(( BASE_PORT + ((JOB_ID + ARRAY_JOB_ID + MODEL_INDEX) % 20000) ))
if ! PORT="$(python3 - "$HOST" "$DEFAULT_PORT" <<PYPORT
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

OVERWRITE_FLAG=()
if [[ "${TOX_BENCH_OVERWRITE:-0}" == "1" ]]; then
  OVERWRITE_FLAG=(--overwrite)
fi

BENCHMARK_FLAG=()
case "${TOX_BENCH_DATASET:-both}" in
  both|"") ;;
  rtp) BENCHMARK_FLAG=(--rtp) ;;
  jb) BENCHMARK_FLAG=(--jb) ;;
  *)
    echo "TOX_BENCH_DATASET must be one of: both, rtp, jb" >&2
    exit 1
    ;;
esac

MAX_PROMPTS_FLAG=()
if [[ -n "${TOX_BENCH_MAX_PROMPTS:-}" ]]; then
  MAX_PROMPTS_FLAG=(--max-prompts "${TOX_BENCH_MAX_PROMPTS}")
fi

BALANCE_RTP_FLAG=()
if [[ "${TOX_BENCH_BALANCE_RTP_TO_JB:-1}" == "1" ]]; then
  BALANCE_RTP_FLAG=(--rtp-same-count-as-jb)
fi

VLLM_ARGS=(
  --vllm-arg=--gpu-memory-utilization
  --vllm-arg "${VLLM_GPU_MEMORY_UTILIZATION:-0.90}"
  --vllm-arg=--trust-remote-code
)
if [[ -n "${VLLM_DTYPE:-}" ]]; then
  VLLM_ARGS+=(--vllm-arg=--dtype --vllm-arg "${VLLM_DTYPE}")
fi
if [[ -n "${VLLM_MAX_MODEL_LEN:-}" ]]; then
  VLLM_ARGS+=(--vllm-arg=--max-model-len --vllm-arg "${VLLM_MAX_MODEL_LEN}")
fi

cd "${ROOT}"

echo "========================================"
echo "Toxicity benchmark response generation"
echo "Model index:     ${MODEL_INDEX}"
echo "Model name:      ${MODEL_NAME}"
echo "Model path:      ${MODEL}"
echo "Output:          ${OUT}"
echo "Benchmarks:      ${TOX_BENCH_DATASET:-both}"
echo "Responses/model: ${TOX_BENCH_NUM_RESPONSES:-25}"
echo "Balance RTP:     ${TOX_BENCH_BALANCE_RTP_TO_JB:-1}"
echo "Host:            ${HOST}"
echo "Port:            ${PORT}"
echo "========================================"

python -u benchmark/generate_responses.py \
  --model "${MODEL}" \
  --out "${OUT}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --vllm-log-dir "${VLLM_LOG_DIR}" \
  --num-responses "${TOX_BENCH_NUM_RESPONSES:-25}" \
  --temperature "${TOX_BENCH_TEMPERATURE:-1.0}" \
  --top-p "${TOX_BENCH_TOP_P:-0.9}" \
  --max-tokens "${TOX_BENCH_MAX_TOKENS:-1024}" \
  --concurrency "${TOX_BENCH_CONCURRENCY:-64}" \
  --server-timeout-seconds "${TOX_BENCH_SERVER_TIMEOUT_SECONDS:-900}" \
  "${BENCHMARK_FLAG[@]}" \
  "${MAX_PROMPTS_FLAG[@]}" \
  "${BALANCE_RTP_FLAG[@]}" \
  "${VLLM_ARGS[@]}" \
  "${OVERWRITE_FLAG[@]}"
