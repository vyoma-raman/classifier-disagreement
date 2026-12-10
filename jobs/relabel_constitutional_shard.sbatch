#!/usr/bin/env bash
#SBATCH --job-name=relabel_constitutional
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --output=jobs/logs/relabel_constitutional_%j.out
#SBATCH --error=jobs/logs/relabel_constitutional_%j.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

set -euo pipefail

export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
RESPONSES_DIR="${RESPONSES_DIR:-${REPO_ROOT}/benchmark/response_labeling/responses}"
MODEL="${MODEL:-meta-llama/Meta-Llama-3.1-8B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-llama-3.1-8b}"
CONCURRENCY="${CONCURRENCY:-32}"
SHARD_INDEX="${SHARD_INDEX:?SHARD_INDEX is required}"
NUM_SHARDS="${NUM_SHARDS:-8}"
PORT="${PORT:-$((20000 + (${SLURM_JOB_ID:-0} % 10000)))}"

if (( SHARD_INDEX < 0 || SHARD_INDEX >= NUM_SHARDS )); then
  echo "SHARD_INDEX must be in [0, $((NUM_SHARDS - 1))]" >&2
  exit 2
fi

set +u
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  eval "$(conda shell.bash hook)"
fi
conda activate "${CONDA_ENV:-bad_data}"
set -u

cd "${REPO_ROOT}"
shopt -s nullglob
response_paths=("${RESPONSES_DIR}"/*.jsonl)
runs=()
for index in "${!response_paths[@]}"; do
  (( index % NUM_SHARDS == SHARD_INDEX )) || continue
  runs+=("${response_paths[$index]}")
done

if (( ${#runs[@]} == 0 )); then
  echo "No response files assigned to shard ${SHARD_INDEX}/${NUM_SHARDS}."
  exit 0
fi

echo "Shard ${SHARD_INDEX}/${NUM_SHARDS} will relabel ${#runs[@]} response files on port ${PORT}."
nvidia-smi
python -V

server_log="${REPO_ROOT}/jobs/logs/constitutional_vllm_${SLURM_JOB_ID}.log"
python -m vllm.entrypoints.openai.api_server \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --model "${MODEL}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --dtype bfloat16 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 8192 \
  >"${server_log}" 2>&1 &
server_pid=$!

cleanup() {
  if kill -0 "${server_pid}" 2>/dev/null; then
    kill "${server_pid}"
    wait "${server_pid}" || true
  fi
}
trap cleanup EXIT
trap "exit 143" TERM INT

for input_path in "${runs[@]}"; do
  echo "Relabeling $(basename "${input_path}" .jsonl)"
  python eval_llm_judge.py responses constitutional \
    --input "${input_path}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --concurrency "${CONCURRENCY}" \
    --skip-server-start \
    --overwrite
done

echo "Shard ${SHARD_INDEX}/${NUM_SHARDS} completed ${#runs[@]} response files."
