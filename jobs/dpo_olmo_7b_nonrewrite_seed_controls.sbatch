#!/usr/bin/env bash
#SBATCH --job-name=olmo_dpo_seedctl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --array=1-19
#SBATCH --output=jobs/logs/%x_%A_%a.out
#SBATCH --error=jobs/logs/%x_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

set -euo pipefail

export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/preference_data/pairs/qwen_14b/archived/candidates_5_balanced_valid_seed42/data}"
HH_RLHF_PATH="${HH_RLHF_PATH:-${REPO_ROOT}/preference_data/pairs/hh_rlhf_helpful_base_10000_pairs.jsonl}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/alignment/models}"
BASE_MODEL="${BASE_MODEL:-allenai/Olmo-3-1025-7B}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"

DETECTORS=(
  perspective
  openai_moderation
  roberta
  toxigen_hatebert
  hatexplain
  llama_guard
  judge_constitutional
  judge_generic
  judge_harmbench
  judge_safety_pretraining
)

DETECTOR_ID=$((TASK_ID / 2))
TRAIN_SEED=$((TASK_ID % 2))
if (( DETECTOR_ID >= ${#DETECTORS[@]} )); then
  echo "Invalid task ${TASK_ID}; expected 0-$((2 * ${#DETECTORS[@]} - 1))" >&2
  exit 2
fi

DETECTOR="${DETECTORS[$DETECTOR_ID]}"
DATASET_PATH="${DATA_DIR}/${DETECTOR}_strong_pairs.jsonl"
OUT_DIR="${OUT_ROOT}/olmo_7b_${DETECTOR}_strong_5candidates_balanced_hh_rlhf_mix_flip0pct_seed${TRAIN_SEED}"

test -f "${DATASET_PATH}"
test -f "${HH_RLHF_PATH}"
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
echo "========================================"
echo "JOB START: $(date)"
echo "HOST=$(hostname)"
echo "TASK_ID=${TASK_ID}"
echo "DETECTOR=${DETECTOR}"
echo "FLIP_PERCENT=0"
echo "TRAIN_SEED=${TRAIN_SEED}"
echo "DATASET_PATH=${DATASET_PATH}"
echo "HH_RLHF_PATH=${HH_RLHF_PATH}"
echo "OUT_DIR=${OUT_DIR}"
nvidia-smi
python -V
which python
echo "========================================"

python alignment/dpo.py \
  --dataset-path "${DATASET_PATH}" \
  --mix-hh-rlhf \
  --hh-rlhf-path "${HH_RLHF_PATH}" \
  --flip-percent 0 \
  --flip-seed 42 \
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

ELAPSED=$(($(date +%s) - START_TS))
echo "========================================"
echo "JOB END:   $(date)"
echo "ELAPSED:  ${ELAPSED}s ($(printf '%02dh:%02dm:%02ds\n' \
  $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))))"
echo "========================================"
