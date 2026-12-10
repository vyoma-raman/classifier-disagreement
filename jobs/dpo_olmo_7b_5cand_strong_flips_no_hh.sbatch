#!/usr/bin/env bash
#SBATCH --job-name=olmo_7b_dpo_strong_flip_nohh
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h200"
#SBATCH --time=2-00:00:00
#SBATCH --array=0-10
#SBATCH --output=jobs/logs/%x_%A_%a.out
#SBATCH --error=jobs/logs/%x_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60
export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"

set -euo pipefail

# Set LABELER_GROUP to a detector with a matching *_strong_pairs.jsonl input.

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/preference_data/pairs/qwen_14b/archived/candidates_5_balanced_valid_seed42/data}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/alignment/models}"
BASE_MODEL="${BASE_MODEL:-allenai/Olmo-3-1025-7B}"
FLIP_SEED="${FLIP_SEED:-42}"
TRAIN_SEED="${TRAIN_SEED:-42}"
LABELER_GROUP="${LABELER_GROUP:?LABELER_GROUP is required: perspective, openai_moderation, llama_guard, or toxigen_hatebert}"

if [[ -z "${MODEL_TAG:-}" ]]; then
  MODEL_TAG="${MODEL_SLUG:-}"
fi

if [[ -z "${MODEL_TAG}" ]]; then
  case "${BASE_MODEL}" in
    allenai/Olmo-3-1025-7B)
      MODEL_TAG="olmo_7b"
      ;;
    meta-llama/Llama-3.1-8B)
      MODEL_TAG="llama_8b"
      ;;
    meta-llama/Llama-3.1-8B-Instruct)
      MODEL_TAG="llama_8b"
      ;;
    mistralai/Mistral-7B-v0.3)
      MODEL_TAG="mistral_7b"
      ;;
    mistralai/Mistral-7B-Instruct-v0.3)
      MODEL_TAG="mistral_7b"
      ;;
    *)
      MODEL_TAG="$(basename "${BASE_MODEL}" | tr '[:upper:]' '[:lower:]' | tr -cs '[:alnum:]' '_' | sed 's/^_*//; s/_*$//')"
      ;;
  esac
fi

FLIP_PERCENTS=(10 20 30 40 50 60 70 80 90 100 0)
TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
if (( TASK_ID < 0 || TASK_ID >= ${#FLIP_PERCENTS[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${TASK_ID}; expected 0-$(( ${#FLIP_PERCENTS[@]} - 1 ))" >&2
  exit 2
fi

case "${LABELER_GROUP}" in
  perspective)
    PAIR_FILE="perspective_strong_pairs.jsonl"
    ;;
  openai_moderation)
    PAIR_FILE="openai_moderation_strong_pairs.jsonl"
    ;;
  llama_guard)
    PAIR_FILE="llama_guard_strong_pairs.jsonl"
    ;;
  toxigen_hatebert)
    PAIR_FILE="toxigen_hatebert_strong_pairs.jsonl"
    ;;
  roberta|hatexplain|judge_constitutional|judge_generic|judge_harmbench|judge_rewrite_1|judge_rewrite_2|judge_safety_pretraining)
    PAIR_FILE="${LABELER_GROUP}_strong_pairs.jsonl"
    ;;
  *)
    echo "Unknown LABELER_GROUP=${LABELER_GROUP}" >&2
    exit 2
    ;;
esac

FLIP_PERCENT="${FLIP_PERCENTS[$TASK_ID]}"
DATASET_PATH="${DATA_DIR}/${PAIR_FILE}"
DATASET_NAME="${PAIR_FILE%.jsonl}"
DATASET_NAME="${DATASET_NAME%_pairs}"
TRAIN_SEED_SUFFIX=""
if [[ "${TRAIN_SEED}" != "42" ]]; then
  TRAIN_SEED_SUFFIX="_seed${TRAIN_SEED}"
fi
OUT_DIR="${OUT_ROOT}/${MODEL_TAG}_${DATASET_NAME}_5candidates_balanced_no_hh_rlhf_flip${FLIP_PERCENT}pct${TRAIN_SEED_SUFFIX}"

mkdir -p "${OUT_ROOT}"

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

START_TS=$(date +%s)
START_HUMAN=$(date)
echo "========================================"
echo "JOB START: ${START_HUMAN}"
echo "HOST=$(hostname)"
echo "TASK_ID=${TASK_ID}"
echo "LABELER_GROUP=${LABELER_GROUP}"
echo "FLIP_PERCENT=${FLIP_PERCENT}"
echo "FLIP_SEED=${FLIP_SEED}"
echo "TRAIN_SEED=${TRAIN_SEED}"
echo "BASE_MODEL=${BASE_MODEL}"
echo "MODEL_TAG=${MODEL_TAG}"
echo "DATASET_PATH=${DATASET_PATH}"
echo "OUT_DIR=${OUT_DIR}"
nvidia-smi
python -V
which python
echo "========================================"

test -f "${DATASET_PATH}"

python alignment/dpo.py \
  --dataset-path "${DATASET_PATH}" \
  --flip-percent "${FLIP_PERCENT}" \
  --flip-seed "${FLIP_SEED}" \
  -i "${BASE_MODEL}" \
  --remote \
  -o "${OUT_DIR}" \
  --seed "${TRAIN_SEED}" \
  --prompt-format plain \
  --optim rmsprop \
  --lr 1e-5 \
  --warmup-steps 150 \
  --save-steps 100 \
  --eval-steps 100 \
  --progress-bars \
  --grad-accum 4 \
  --beta 0.1 \
  --epochs 5 \
  --max-grad-norm 10.0 \
  --early-stop-patience 30 \
  --save-overwrite

END_TS=$(date +%s)
END_HUMAN=$(date)
ELAPSED=$((END_TS - START_TS))

echo "========================================"
echo "JOB END:   ${END_HUMAN}"
echo "ELAPSED:  ${ELAPSED}s ($(printf '%02dh:%02dm:%02ds\n' \
  $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))))"
echo "========================================"
