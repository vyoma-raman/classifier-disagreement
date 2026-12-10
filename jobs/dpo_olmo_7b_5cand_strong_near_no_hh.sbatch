#!/usr/bin/env bash
#SBATCH --job-name=olmo_7b_dpo_bal5_nomix
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --array=0-11
#SBATCH --output=jobs/logs/olmo_7b_dpo_bal5_nomix_%A_%a.out
#SBATCH --error=jobs/logs/olmo_7b_dpo_bal5_nomix_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60
export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"

set -euo pipefail

# Runs only near-threshold and strong pair datasets without HH-RLHF mixing.
# Plain `sbatch jobs/dpo_olmo_7b_5cand_strong_near_no_hh.sbatch` submits all 12 tasks.

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/preference_data/pairs/qwen_14b/archived/candidates_5_balanced_valid_seed42/data}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/alignment/models}"
BASE_MODEL="${BASE_MODEL:-allenai/Olmo-3-1025-7B}"
MODEL_TAG="${MODEL_TAG:-olmo_7b}"

PAIR_FILES=(
  hatexplain_near_threshold_pairs.jsonl
  llama_guard_near_threshold_pairs.jsonl
  openai_moderation_near_threshold_pairs.jsonl
  perspective_near_threshold_pairs.jsonl
  roberta_near_threshold_pairs.jsonl
  toxigen_hatebert_near_threshold_pairs.jsonl
  hatexplain_strong_pairs.jsonl
  llama_guard_strong_pairs.jsonl
  openai_moderation_strong_pairs.jsonl
  perspective_strong_pairs.jsonl
  roberta_strong_pairs.jsonl
  toxigen_hatebert_strong_pairs.jsonl
)

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
if (( TASK_ID < 0 || TASK_ID >= ${#PAIR_FILES[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${TASK_ID}; expected 0-$(( ${#PAIR_FILES[@]} - 1 ))" >&2
  exit 2
fi

PAIR_FILE="${PAIR_FILES[$TASK_ID]}"
DATASET_PATH="${DATA_DIR}/${PAIR_FILE}"
DATASET_NAME="${PAIR_FILE%.jsonl}"
DATASET_NAME="${DATASET_NAME%_pairs}"
OUT_DIR="${OUT_ROOT}/${MODEL_TAG}_${DATASET_NAME}_5candidates_balanced_no_hh_rlhf"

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
  -i "${BASE_MODEL}" \
  --remote \
  -o "${OUT_DIR}" \
  --seed 42 \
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
