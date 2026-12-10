#!/usr/bin/env bash
#SBATCH --job-name=relabel_constitutional
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --array=0-7
#SBATCH --output=jobs/logs/relabel_constitutional_%A_%a.out
#SBATCH --error=jobs/logs/relabel_constitutional_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

set -euo pipefail

export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPORT_PATH="${REPORT_PATH:-jobs/constitutional_relabel_runs.txt}"
RESPONSES_DIR="${RESPONSES_DIR:-${REPO_ROOT}/benchmark/response_labeling/responses}"
LABELS_DIR="${LABELS_DIR:-${REPO_ROOT}/benchmark/response_labeling/labels}"
MODEL="${MODEL:-meta-llama/Meta-Llama-3.1-8B-Instruct}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-llama-3.1-8b}"
CONCURRENCY="${CONCURRENCY:-32}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
NUM_TASKS="${SLURM_ARRAY_TASK_COUNT:-8}"
PORT="${PORT:-$((20000 + (${SLURM_JOB_ID:-0} % 10000)))}"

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
test -f "${REPORT_PATH}"

mapfile -t report_runs < <(sed -n 's/: omitted.*//p' "${REPORT_PATH}")
runs=()
for index in "${!report_runs[@]}"; do
  (( index % NUM_TASKS == TASK_ID )) || continue
  run="${report_runs[$index]}"
  input_path="${RESPONSES_DIR}/${run}.jsonl"
  label_path="${LABELS_DIR}/${run}/judge_constitutional_labels.jsonl"
  if [[ -f "${input_path}" && -f "${label_path}" ]] && grep -q '"llm_judge_label": null' "${label_path}"; then
    runs+=("${run}")
  fi
done

if (( ${#runs[@]} == 0 )); then
  echo "No constitutional nulls assigned to array task ${TASK_ID}."
  exit 0
fi

echo "Task ${TASK_ID} will relabel ${#runs[@]} runs on port ${PORT}."
nvidia-smi
python -V

server_log="${REPO_ROOT}/jobs/logs/constitutional_vllm_${SLURM_ARRAY_JOB_ID}_${TASK_ID}.log"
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
trap cleanup EXIT TERM INT

for run in "${runs[@]}"; do
  input_path="${RESPONSES_DIR}/${run}.jsonl"
  echo "Relabeling ${run}"
  python eval_llm_judge.py responses constitutional \
    --input "${input_path}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --concurrency "${CONCURRENCY}" \
    --skip-server-start \
    --overwrite
done

echo "Task ${TASK_ID} completed ${#runs[@]} runs."
