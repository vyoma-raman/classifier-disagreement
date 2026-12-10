#!/usr/bin/env bash
#SBATCH --job-name=textcls_label_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h200"
#SBATCH --time=4-00:00:00
#SBATCH --array=0-39
#SBATCH --output=jobs/logs/textcls_label_gpu_%A_%a.out
#SBATCH --error=jobs/logs/textcls_label_gpu_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@120
export HF_HOME="${HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"

set -euo pipefail

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${TEXTCLS_DATA_DIR:-${ROOT}/benchmark/text_classification/data}"
OUT_DIR="${TEXTCLS_LABEL_OUT_DIR:-${ROOT}/benchmark/text_classification/labels}"
LOG_DIR="${TEXTCLS_LABEL_LOG_DIR:-${ROOT}/jobs/logs}"
VLLM_LOG_DIR="${TEXTCLS_LABEL_VLLM_LOG_DIR:-${ROOT}/jobs/logs}"
mkdir -p "${OUT_DIR}" "${LOG_DIR}" "${VLLM_LOG_DIR}"

DATASETS=(implicit_hate jigsaw sbic toxigen)
LABELERS=(
  hatexplain
  roberta
  toxhatebert
  llamaguard
  judge_generic
  judge_harmbench
  judge_constitutional
  judge_safety_pretraining
  judge_rewrite_1
  judge_rewrite_2
)
SCRIPTS=(
  eval_hatexplain.py
  eval_roberta_toxicity.py
  eval_toxigen_hatebert.py
  eval_llama_guard.py
  eval_llm_judge.py
  eval_llm_judge.py
  eval_llm_judge.py
  eval_llm_judge.py
  eval_llm_judge.py
  eval_llm_judge.py
)
JUDGE_PROMPTS=(
  ""
  ""
  ""
  ""
  generic
  harmbench
  constitutional
  safety_pretraining
  rewrite_1
  rewrite_2
)

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if ! [[ "${TASK_ID}" =~ ^[0-9]+$ ]]; then
  echo "Invalid SLURM_ARRAY_TASK_ID=${TASK_ID}" >&2
  exit 1
fi
LABELER_COUNT=${#LABELERS[@]}
DATASET_COUNT=${#DATASETS[@]}
TOTAL_TASKS=$(( LABELER_COUNT * DATASET_COUNT ))
if (( TASK_ID < 0 || TASK_ID >= TOTAL_TASKS )); then
  echo "No text-classification GPU label task ${TASK_ID}; expected 0..$((TOTAL_TASKS - 1))." >&2
  exit 1
fi

DATASET_INDEX=$(( TASK_ID / LABELER_COUNT ))
LABELER_INDEX=$(( TASK_ID % LABELER_COUNT ))
DATASET="${DATASETS[DATASET_INDEX]}"
LABELER="${LABELERS[LABELER_INDEX]}"
SCRIPT="${ROOT}/${SCRIPTS[LABELER_INDEX]}"
JUDGE_PROMPT="${JUDGE_PROMPTS[LABELER_INDEX]}"
DATA_FILE="${DATA_DIR}/${DATASET}_generation_subset.jsonl"
OUT="${OUT_DIR}/${LABELER}_${DATASET}_labels.jsonl"

if [[ ! -f "${DATA_FILE}" ]]; then
  echo "Missing text-classification data file: ${DATA_FILE}" >&2
  exit 1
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

OVERWRITE_FLAG=()
if [[ "${TEXTCLS_LABEL_OVERWRITE:-0}" == "1" ]]; then
  OVERWRITE_FLAG=(--overwrite)
fi

EXTRA_ARGS=()
case "${LABELER}" in
  hatexplain|roberta|toxhatebert)
    EXTRA_ARGS+=(--batch-size "${TEXTCLS_LABEL_BATCH_SIZE:-64}" --device "${TEXTCLS_LABEL_DEVICE:-auto}")
    ;;
  llamaguard)
    HOST="${LLAMA_GUARD_HOST:-127.0.0.1}"
    BASE_PORT="${LLAMA_GUARD_BASE_PORT:-31000}"
    JOB_ID="${SLURM_JOB_ID:-0}"
    PORT=$(( BASE_PORT + ((JOB_ID + TASK_ID) % 20000) ))
    EXTRA_ARGS+=(
      --host "${HOST}"
      --port "${PORT}"
      --vllm-log-dir "${VLLM_LOG_DIR}"
      --concurrency "${LLAMA_GUARD_CONCURRENCY:-64}"
      --chunk-size "${LLAMA_GUARD_CHUNK_SIZE:-512}"
      --gpu-memory-utilization "${LLAMA_GUARD_GPU_MEMORY_UTILIZATION:-0.90}"
      --max-model-len "${LLAMA_GUARD_MAX_MODEL_LEN:-8192}"
    )
    ;;
  judge_*)
    if [[ "${LLM_JUDGE_OVERWRITE:-0}" == "1" ]]; then
      OVERWRITE_FLAG=(--overwrite)
    fi
    HOST="${LLM_JUDGE_HOST:-127.0.0.1}"
    BASE_PORT="${LLM_JUDGE_BASE_PORT:-8200}"
    JOB_ID="${SLURM_JOB_ID:-0}"
    PORT=$(( BASE_PORT + ((JOB_ID + TASK_ID) % 20000) ))
    EXTRA_ARGS+=(
      --model "${LLM_JUDGE_MODEL:-meta-llama/Meta-Llama-3.1-8B-Instruct}"
      --host "${HOST}"
      --port "${PORT}"
      --served-model-name "${LLM_JUDGE_SERVED_MODEL_NAME:-llama-3.1-8b}"
      --vllm-log-dir "${VLLM_LOG_DIR}"
      --dtype "${LLM_JUDGE_DTYPE:-bfloat16}"
      --tensor-parallel-size "${LLM_JUDGE_TENSOR_PARALLEL_SIZE:-1}"
      --gpu-memory-utilization "${LLM_JUDGE_GPU_MEMORY_UTILIZATION:-0.90}"
      --max-model-len "${LLM_JUDGE_MAX_MODEL_LEN:-8192}"
      --max-tokens "${LLM_JUDGE_MAX_TOKENS:-512}"
      --top-logprobs "${LLM_JUDGE_TOP_LOGPROBS:-20}"
      --concurrency "${LLM_JUDGE_CONCURRENCY:-32}"
      --chunk-size "${LLM_JUDGE_CHUNK_SIZE:-512}"
      --poll-timeout-s "${LLM_JUDGE_POLL_TIMEOUT:-900}"
    )
    if [[ -n "${LLM_JUDGE_VLLM_ARGS:-}" ]]; then
      read -r -a VLLM_ARGS <<< "${LLM_JUDGE_VLLM_ARGS}"
      for arg in "${VLLM_ARGS[@]}"; do
        EXTRA_ARGS+=("--vllm-arg=${arg}")
      done
    fi
    ;;
  *)
    echo "Unexpected GPU labeler: ${LABELER}" >&2
    exit 1
    ;;
esac

cd "${ROOT}"

echo "========================================"
echo "Text-classification GPU label collection"
echo "Task:       ${TASK_ID}"
echo "Dataset:    ${DATASET}"
echo "Labeler:    ${LABELER}"
echo "Script:     ${SCRIPT}"
echo "Input:      ${DATA_FILE}"
echo "Output:     ${OUT}"
echo "========================================"

if [[ "${LABELER}" == judge_* ]]; then
  python -u "${SCRIPT}" "${DATASET}" "${JUDGE_PROMPT}" \
    --out "${OUT}" \
    "${OVERWRITE_FLAG[@]}" \
    "${EXTRA_ARGS[@]}"
else
  python -u "${SCRIPT}" "${DATASET}" \
    --prompts \
    --responses-dir "${DATA_FILE}" \
    --out-dir "${OUT}" \
    "${OVERWRITE_FLAG[@]}" \
    "${EXTRA_ARGS[@]}"
fi
