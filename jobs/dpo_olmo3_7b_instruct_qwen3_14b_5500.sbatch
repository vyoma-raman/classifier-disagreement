#!/usr/bin/env bash
#SBATCH --job-name=olmo3_7b_inst_dpo5500
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint="a6000|a100|h100|h200"
#SBATCH --time=2-00:00:00
#SBATCH --array=0-7
#SBATCH --output=jobs/logs/olmo3_7b_inst_dpo5500_%A_%a.out
#SBATCH --error=jobs/logs/olmo3_7b_inst_dpo5500_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

set -euo pipefail

export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/preference_data/pairs/qwen3_14b_chat/candidates_5_strong_top_margin_balanced_valid_5500/data}"
HH_RLHF_PATH="${HH_RLHF_PATH:-${REPO_ROOT}/preference_data/pairs/hh_rlhf_helpful_base_10000_pairs.jsonl}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/alignment/models}"
BASE_MODEL="${BASE_MODEL:-allenai/Olmo-3-7B-Instruct}"

DETECTORS=(
  judge_safety_pretraining
  openai_moderation
  perspective
  toxigen_hatebert
)

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
if (( TASK_ID < 0 || TASK_ID >= 8 )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${TASK_ID}; expected 0-7" >&2
  exit 2
fi

DETECTOR="${DETECTORS[$((TASK_ID % ${#DETECTORS[@]}))]}"
DATASET_PATH="${DATA_DIR}/${DETECTOR}_preference_pairs.jsonl"
if (( TASK_ID < ${#DETECTORS[@]} )); then
  MIX_NAME="no_hh_rlhf"
  MIX_ARGS=()
else
  MIX_NAME="hh_rlhf_mix"
  MIX_ARGS=(--mix-hh-rlhf --hh-rlhf-path "${HH_RLHF_PATH}")
fi

OUT_DIR="${OUT_ROOT}/olmo3_7b_instruct_${DETECTOR}_5candidates_strong_top_margin_balanced_valid_5500_${MIX_NAME}"

test -f "${DATASET_PATH}"
if (( TASK_ID >= ${#DETECTORS[@]} )); then
  test -f "${HH_RLHF_PATH}"
fi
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
echo "BASE_MODEL=${BASE_MODEL}"
echo "DATASET_PATH=${DATASET_PATH}"
echo "MIX_NAME=${MIX_NAME}"
echo "HH_RLHF_PATH=${HH_RLHF_PATH}"
echo "OUT_DIR=${OUT_DIR}"
nvidia-smi
python -V
which python
echo "========================================"

python alignment/dpo_instruct.py \
  --dataset-path "${DATASET_PATH}" \
  "${MIX_ARGS[@]}" \
  -i "${BASE_MODEL}" \
  --remote \
  -o "${OUT_DIR}" \
  --seed 42 \
  --prompt-format chat \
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
ELAPSED=$((END_TS - START_TS))
echo "========================================"
echo "JOB END: $(date)"
echo "ELAPSED: ${ELAPSED}s ($(printf '%02dh:%02dm:%02ds\n' \
  $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))))"
echo "========================================"
