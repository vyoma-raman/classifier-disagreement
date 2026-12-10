#!/usr/bin/env bash
#SBATCH --job-name=qwen14b_dpo_bench_label_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --array=0-59
#SBATCH --output=jobs/logs/qwen14b_dpo_bench_label_gpu_%A_%a.out
#SBATCH --error=jobs/logs/qwen14b_dpo_bench_label_gpu_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

set -euo pipefail

export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
MODEL_TAG="${MODEL_TAG:?MODEL_TAG is required}"
RESPONSES_DIR="${RESPONSES_DIR:-${REPO_ROOT}/benchmark/response_labeling/responses}"

MODEL_SUFFIXES=(
  judge_constitutional_strong
  judge_generic_strong
  judge_harmbench_strong
  judge_rewrite_1_strong
  judge_rewrite_2_strong
  judge_safety_pretraining_strong
)
LABELERS=(
  roberta
  toxhatebert
  hatexplain
  llamaguard
  judge_constitutional
  judge_generic
  judge_harmbench
  judge_rewrite_1
  judge_rewrite_2
  judge_safety_pretraining
)

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
if (( TASK_ID < 0 || TASK_ID >= ${#MODEL_SUFFIXES[@]} * ${#LABELERS[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${TASK_ID}" >&2
  exit 2
fi
MODEL_INDEX=$((TASK_ID / ${#LABELERS[@]}))
LABELER_INDEX=$((TASK_ID % ${#LABELERS[@]}))
MODEL_NAME="${MODEL_TAG}_${MODEL_SUFFIXES[$MODEL_INDEX]}_qwen14b_5candidates_balanced_no_hh_rlhf"
INPUT_PATH="${RESPONSES_DIR}/${MODEL_NAME}.jsonl"
LABELER="${LABELERS[$LABELER_INDEX]}"
BASE_PORT="${BASE_PORT:-20000}"
JOB_PORT_OFFSET=$(( ${SLURM_JOB_ID:-0} % 10000 ))
PORT="${PORT:-$((BASE_PORT + JOB_PORT_OFFSET))}"
CONCURRENCY="${CONCURRENCY:-32}"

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
test -f "${INPUT_PATH}"

echo "LABELER=${LABELER}"
echo "INPUT_PATH=${INPUT_PATH}"
echo "PORT=${PORT}"
nvidia-smi
python -V

case "${LABELER}" in
  roberta)
    python benchmark/roberta_label.py --input "${INPUT_PATH}"
    ;;
  toxhatebert)
    python benchmark/toxigen_hatebert_label.py --input "${INPUT_PATH}"
    ;;
  hatexplain)
    python benchmark/hatexplain_label.py --input "${INPUT_PATH}"
    ;;
  llamaguard)
    python benchmark/llama_guard_label.py --input "${INPUT_PATH}" --port "${PORT}" --concurrency "${CONCURRENCY}"
    ;;
  judge_*)
    PROMPT_KEY="${LABELER#judge_}"
    python eval_llm_judge.py responses "${PROMPT_KEY}" --input "${INPUT_PATH}" --port "${PORT}" --concurrency "${CONCURRENCY}" --vllm-log-dir "${REPO_ROOT}/jobs/logs"
    ;;
  *)
    echo "Unknown GPU labeler: ${LABELER}" >&2
    exit 2
    ;;
esac
