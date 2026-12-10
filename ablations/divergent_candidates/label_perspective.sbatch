#!/usr/bin/env bash
#SBATCH --job-name=abl_div_perspective
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=ablations/logs/abl_div_perspective_%j.out
#SBATCH --error=ablations/logs/abl_div_perspective_%j.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60
#SBATCH --requeue

set -euo pipefail
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
INPUT_PATH="${INPUT_PATH:-${ROOT}/ablations/divergent_candidates/candidate_responses/qwen3_14b_prompt_variants_temp13.jsonl}"
LABELER="perspective"
LABELS_ROOT="${CANDIDATE_LABELS_DIR:-${ROOT}/ablations/divergent_candidates/candidate_labels}"
MODEL_NAME="${CANDIDATE_MODEL_NAME:-$(basename "${INPUT_PATH}" .jsonl)}"
OUT_DIR="${LABELS_ROOT}/${MODEL_NAME}"
mkdir -p "${OUT_DIR}"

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

OVERWRITE_ARGS=()
if [[ "${CANDIDATE_LABEL_OVERWRITE:-0}" == "1" ]]; then
  OVERWRITE_ARGS+=(--overwrite)
fi

echo "LABELER=${LABELER}"
echo "INPUT_PATH=${INPUT_PATH}"
echo "OUT_DIR=${OUT_DIR}"

case "${LABELER}" in
  openai)
    python preference_data/openai_moderation_preference_label.py \
      --input "${INPUT_PATH}" \
      --out "${OUT_DIR}/openai_moderation_labels.jsonl" \
      --workers "${OPENAI_WORKERS:-32}" \
      "${OVERWRITE_ARGS[@]}"
    ;;
  perspective)
    python preference_data/perspective_preference_label.py \
      --input "${INPUT_PATH}" \
      --out "${OUT_DIR}/perspective_labels.jsonl" \
      --workers "${PERSPECTIVE_WORKERS:-6}" \
      --api-key-name PERSPECTIVE_API_KEY \
      --api-key-name PERSPECTIVE_API_KEY2 \
      --api-key-name PERSPECTIVE_API_KEY3 \
      "${OVERWRITE_ARGS[@]}"
    ;;
  *)
    echo "Unknown candidate API labeler: ${LABELER}" >&2
    exit 2
    ;;
esac
