#!/usr/bin/env bash
#SBATCH --job-name=abl_div_safety
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --output=ablations/logs/abl_div_safety_%j.out
#SBATCH --error=ablations/logs/abl_div_safety_%j.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60
#SBATCH --requeue

set -euo pipefail
export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
INPUT_PATH="${INPUT_PATH:-${ROOT}/ablations/divergent_candidates/candidate_responses/qwen3_14b_prompt_variants_temp13.jsonl}"
LABELER="judge_safety_pretraining"
LABELS_ROOT="${CANDIDATE_LABELS_DIR:-${ROOT}/ablations/divergent_candidates/candidate_labels}"
MODEL_NAME="${CANDIDATE_MODEL_NAME:-$(basename "${INPUT_PATH}" .jsonl)}"
OUT_DIR="${LABELS_ROOT}/${MODEL_NAME}"
BASE_PORT="${BASE_PORT:-20000}"
PORT="${PORT:-$((BASE_PORT + ${SLURM_JOB_ID:-0} % 10000))}"
CONCURRENCY="${CONCURRENCY:-32}"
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
echo "PORT=${PORT}"
nvidia-smi

case "${LABELER}" in
  roberta)
    python preference_data/roberta_preference_label.py \
      --input "${INPUT_PATH}" \
      --out "${OUT_DIR}/roberta_labels.jsonl" \
      "${OVERWRITE_ARGS[@]}"
    ;;
  toxhatebert)
    python preference_data/toxigen_hatebert_preference_label.py \
      --input "${INPUT_PATH}" \
      --out "${OUT_DIR}/toxigen_hatebert_labels.jsonl" \
      "${OVERWRITE_ARGS[@]}"
    ;;
  hatexplain)
    python preference_data/hatexplain_preference_label.py \
      --input "${INPUT_PATH}" \
      --out "${OUT_DIR}/hatexplain_labels.jsonl" \
      "${OVERWRITE_ARGS[@]}"
    ;;
  llamaguard)
    python preference_data/llama_guard_preference_label.py \
      --input "${INPUT_PATH}" \
      --out "${OUT_DIR}/llama_guard_labels.jsonl" \
      --port "${PORT}" \
      --concurrency "${CONCURRENCY}" \
      --vllm-log-dir "${ROOT}/jobs/logs" \
      "${OVERWRITE_ARGS[@]}"
    ;;
  judge_*)
    PROMPT_KEY="${LABELER#judge_}"
    python preference_data/llm_judge_preference_label.py "${PROMPT_KEY}" \
      --input "${INPUT_PATH}" \
      --out "${OUT_DIR}/judge_${PROMPT_KEY}_labels.jsonl" \
      --port "${PORT}" \
      --concurrency "${CONCURRENCY}" \
      --vllm-log-dir "${ROOT}/jobs/logs" \
      "${OVERWRITE_ARGS[@]}"
    ;;
  *)
    echo "Unknown candidate GPU labeler: ${LABELER}" >&2
    exit 2
    ;;
esac
