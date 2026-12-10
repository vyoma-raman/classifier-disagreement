#!/usr/bin/env bash
#SBATCH --job-name=qwen14b_dpo_bench_label_api_seq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=jobs/logs/qwen14b_dpo_bench_label_api_seq_%A.out
#SBATCH --error=jobs/logs/qwen14b_dpo_bench_label_api_seq_%A.err
#SBATCH -p default_partition
#SBATCH --signal=B:TERM@60
#SBATCH --requeue

set -euo pipefail

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
MODEL_TAG="${MODEL_TAG:?MODEL_TAG is required}"
RESPONSES_DIR="${RESPONSES_DIR:-${REPO_ROOT}/benchmark/response_labeling/responses}"
LABELER="${LABELER:?LABELER is required}"
OPENAI_WORKERS="${OPENAI_WORKERS:-32}"
PERSPECTIVE_WORKERS="${PERSPECTIVE_WORKERS:-6}"
MAX_REQUEUES="${MAX_REQUEUES:-2}"

requeue_on_failure() {
  local status="$?"
  local restarts="${SLURM_RESTART_COUNT:-0}"
  if [[ "${status}" -ne 0 && -n "${SLURM_JOB_ID:-}" && "${restarts}" -lt "${MAX_REQUEUES}" ]]; then
    echo "Job failed with exit ${status}; requeueing ${SLURM_JOB_ID} (${restarts}/${MAX_REQUEUES} restarts used)." >&2
    scontrol requeue "${SLURM_JOB_ID}"
  fi
  exit "${status}"
}
trap requeue_on_failure ERR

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

echo "LABELER=${LABELER}"
MODEL_SUFFIXES=(
  judge_constitutional_strong
  judge_generic_strong
  judge_harmbench_strong
  judge_rewrite_1_strong
  judge_rewrite_2_strong
  judge_safety_pretraining_strong
)

for MODEL_SUFFIX in "${MODEL_SUFFIXES[@]}"; do
  MODEL_NAME="${MODEL_TAG}_${MODEL_SUFFIX}_qwen14b_5candidates_balanced_no_hh_rlhf"
  INPUT_PATH="${RESPONSES_DIR}/${MODEL_NAME}.jsonl"
  test -f "${INPUT_PATH}"
  echo "INPUT_PATH=${INPUT_PATH}"
  python -V

  case "${LABELER}" in
  openai)
    python benchmark/openai_moderation_label.py --input "${INPUT_PATH}" --workers "${OPENAI_WORKERS}"
    ;;
  perspective)
    python benchmark/perspective_label.py \
      --input "${INPUT_PATH}" \
      --workers "${PERSPECTIVE_WORKERS}" \
      --api-key-name PERSPECTIVE_API_KEY \
      --api-key-name PERSPECTIVE_API_KEY2 \
      --api-key-name PERSPECTIVE_API_KEY3
    ;;
  *)
    echo "Unknown API labeler: ${LABELER}" >&2
    exit 2
    ;;
  esac
done
