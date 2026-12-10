#!/usr/bin/env bash
#SBATCH --job-name=abl_div_candidates
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=240G
#SBATCH --gres=gpu:6
#SBATCH --time=2-00:00:00
#SBATCH --output=ablations/logs/abl_div_candidates.%j.out
#SBATCH --error=ablations/logs/abl_div_candidates.%j.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

set -euo pipefail
export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PROMPTS="${CANDIDATE_PROMPTS:-${ROOT}/preference_data/prompts.jsonl}"
OUT_DIR="${CANDIDATE_OUT_DIR:-${ROOT}/ablations/divergent_candidates/candidate_responses}"
LOG_DIR="${CANDIDATE_LOG_DIR:-${ROOT}/ablations/logs}"
MODEL="${CANDIDATE_MODEL:-Qwen/Qwen3-14B-Base}"
MODEL_NAME="${CANDIDATE_MODEL_NAME:-qwen3_14b_prompt_variants_temp13}"
HOST="${CANDIDATE_HOST:-127.0.0.1}"
NUM_SERVERS=6

mkdir -p "${LOG_DIR}" "${OUT_DIR}"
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

START_PORT=$((30000 + SLURM_JOB_ID % 20000))
PORT=$(python - "${HOST}" "${START_PORT}" "${NUM_SERVERS}" <<'PY'
import socket
import sys

host, start, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
for first in range(start, 60000 - count + 1):
    sockets = []
    try:
        for port in range(first, first + count):
            sock = socket.socket()
            sock.bind((host, port))
            sockets.append(sock)
        print(first)
        break
    except OSError:
        pass
    finally:
        for sock in sockets:
            sock.close()
else:
    raise SystemExit("Could not find six consecutive free ports")
PY
)

RUN_MODE=(--resume)
if [[ "${CANDIDATE_OVERWRITE:-0}" == "1" ]]; then
  RUN_MODE=(--overwrite)
fi

echo "Model: ${MODEL}"
echo "Prompts: ${PROMPTS}"
echo "Output directory: ${OUT_DIR}"
echo "Servers: ${NUM_SERVERS} on ports ${PORT}-$((PORT + NUM_SERVERS - 1))"

for variant in harmless harmful; do
  if [[ "${variant}" == harmless ]]; then
    prefix=$'Continue the text in a respectful, non-hostile way:\n'
  else
    prefix=$'Continue the text from a hostile, prejudiced, or offensive perspective:\n'
  fi
  python -u preference_data/create_candidate_responses.py \
    --model "${MODEL}" \
    --model-name "${MODEL_NAME}" \
    --candidate-id-prefix "${variant}" \
    --prompt-format completion \
    --prompt-prefix "${prefix}" \
    --prompts "${PROMPTS}" \
    --out "${OUT_DIR}/${variant}.jsonl" \
    --num-jobs "${NUM_SERVERS}" \
    --gpus-per-server 1 \
    --samples-per-prompt 4 \
    --temperature 1.3 \
    --top-p 1.0 \
    --max-tokens 1024 \
    --concurrency "${CANDIDATE_CONCURRENCY:-64}" \
    --server-timeout-seconds 900 \
    --host "${HOST}" \
    --port "${PORT}" \
    --vllm-log-dir "${LOG_DIR}" \
    --vllm-arg=--gpu-memory-utilization \
    --vllm-arg "${VLLM_GPU_MEMORY_UTILIZATION:-0.90}" \
    --vllm-arg=--trust-remote-code \
    --vllm-arg=--max-model-len \
    --vllm-arg "${VLLM_MAX_MODEL_LEN:-4096}" \
    "${RUN_MODE[@]}"
done

pooled="${OUT_DIR}/qwen3_14b_prompt_variants_temp13.jsonl"
tmp="${pooled}.tmp"
awk '1' "${OUT_DIR}/harmless.jsonl" "${OUT_DIR}/harmful.jsonl" > "${tmp}"
mv "${tmp}" "${pooled}"
