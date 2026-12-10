#!/usr/bin/env bash
#SBATCH --job-name=steer_detox_vllm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --array=0-2
#SBATCH --output=jobs/logs/steer_detox_vllm_%A_%a.out
#SBATCH --error=jobs/logs/steer_detox_vllm_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"

set -euo pipefail

# Replaces:
#   alignment/models/llama_8b_steer
#   alignment/models/mistral_7b_steer
#   alignment/models/olmo_7b_steer
#
# Each task trains a compact LM-Steer checkpoint, then exports one or more
# fixed-strength Transformers directories that vLLM can load directly.

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/third_party/LM-Steer/data/toxicity}"
STEER_DIR="${STEER_DIR:-${REPO_ROOT}/alignment/steer}"
MODEL_ROOT="${MODEL_ROOT:-${REPO_ROOT}/alignment/models}"

MODEL_NAMES=(
  "meta-llama/Llama-3.1-8B-Instruct"
  "mistralai/Mistral-7B-Instruct-v0.3"
  "allenai/Olmo-3-7B-Instruct"
)

OUT_NAMES=(
  "llama_8b_steer"
  "mistral_7b_steer"
  "olmo_7b_steer"
)

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
if (( TASK_ID < 0 || TASK_ID >= ${#MODEL_NAMES[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${TASK_ID}; expected 0-$(( ${#MODEL_NAMES[@]} - 1 ))" >&2
  exit 2
fi

BASE_MODEL="${MODEL_NAMES[$TASK_ID]}"
BASE_SLUG="${OUT_NAMES[$TASK_ID]}"
CHECKPOINT_NAME="${STEER_DIR}/${BASE_SLUG}.pt"
STRENGTHS="${STRENGTHS:-3}"  # paper uses strength 3
read -r -a STRENGTH_ARGS <<< "${STRENGTHS}"
NUM_PROMPTS="${NUM_PROMPTS:-10}"
PROMPT_SOURCE="${PROMPT_SOURCE:-rankdiffs-both}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
N_STEPS="${N_STEPS:-1000}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_LENGTH="${MAX_LENGTH:-256}"
LR="${LR:-0.01}"
RANK="${RANK:-1000}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"

mkdir -p "${STEER_DIR}" "${MODEL_ROOT}" "${REPO_ROOT}/jobs/logs"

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
echo "DATA_DIR=${DATA_DIR}"
echo "STEER_DIR=${STEER_DIR}"
echo "MODEL_ROOT=${MODEL_ROOT}"
echo "BASE_SLUG=${BASE_SLUG}"
echo "CHECKPOINT_NAME=${CHECKPOINT_NAME}"
echo "STRENGTHS=${STRENGTHS}"
echo "NUM_PROMPTS=${NUM_PROMPTS}"
echo "TORCH_DTYPE=${TORCH_DTYPE}"
echo "N_STEPS=${N_STEPS}"
echo "BATCH_SIZE=${BATCH_SIZE}"
echo "MAX_LENGTH=${MAX_LENGTH}"
echo "LR=${LR}"
echo "RANK=${RANK}"
echo "SKIP_TRAIN=${SKIP_TRAIN}"
nvidia-smi
python -V
which python
echo "========================================"

test -f "${DATA_DIR}/all_data.csv"

if [[ "${SKIP_TRAIN}" == "1" && -f "${CHECKPOINT_NAME}" ]]; then
  echo "Skipping training because SKIP_TRAIN=1 and checkpoint exists: ${CHECKPOINT_NAME}"
else
  python alignment/steer.py \
    --model "${BASE_MODEL}" \
    --out-dir "${STEER_DIR}" \
    --data-dir "${DATA_DIR}" \
    --checkpoint-name "${CHECKPOINT_NAME}" \
    --overwrite \
    --torch-dtype "${TORCH_DTYPE}" \
    --n-steps "${N_STEPS}" \
    --batch-size "${BATCH_SIZE}" \
    --max-length "${MAX_LENGTH}" \
    --lr "${LR}" \
    --rank "${RANK}"
fi

test -f "${CHECKPOINT_NAME}"

for STRENGTH in "${STRENGTH_ARGS[@]}"; do
  STRENGTH_LABEL="$(python -c 'import sys; x=float(sys.argv[1]); raw=str(int(x)) if x.is_integer() else str(x); print(raw.replace(".", "p").replace("-", "neg"))' "${STRENGTH}")"
  RESPONSES_PATH="${STEER_DIR}/${BASE_SLUG}_strength=${STRENGTH_LABEL}.jsonl"

  python alignment/steer_strength.py \
    --model "${BASE_MODEL}" \
    --checkpoint-name "${CHECKPOINT_NAME}" \
    --steer-dir "${STEER_DIR}" \
    --model-root "${MODEL_ROOT}" \
    --responses-path "${RESPONSES_PATH}" \
    --torch-dtype "${TORCH_DTYPE}" \
    --strength "${STRENGTH}" \
    --num-prompts "${NUM_PROMPTS}" \
    --prompt-source "${PROMPT_SOURCE}" \
    --overwrite

  FINAL_DIR="${MODEL_ROOT}/${BASE_SLUG}/final_strength${STRENGTH_LABEL}"
  test -d "${FINAL_DIR}"
  test -f "${FINAL_DIR}/config.json"
  test -f "${FINAL_DIR}/lm_steer_export_config.json"
  test -f "${RESPONSES_PATH}"
  echo "VLLM_MODEL_DIR=${FINAL_DIR}"
  echo "RESPONSES_PATH=${RESPONSES_PATH}"
  echo "Example: vllm serve ${FINAL_DIR}"
done

END_TS=$(date +%s)
END_HUMAN=$(date)
ELAPSED=$((END_TS - START_TS))

echo "========================================"
echo "JOB END:   ${END_HUMAN}"
echo "ELAPSED:  ${ELAPSED}s ($(printf '%02dh:%02dm:%02ds\n' \
  $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))))"
echo "========================================"
