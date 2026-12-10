#!/usr/bin/env bash
#SBATCH --job-name=abl_pref_train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h200
#SBATCH --time=1-00:00:00
#SBATCH --array=0-19%6
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err
#SBATCH --signal=B:TERM@60

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/preference_data"
export HF_HOME="${HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HOME}/.cache/huggingface/token}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
mkdir -p "${ROOT}/ablations/logs" "${ABLATION_ROOT}/models"
mapfile -t rows < <(grep -v '^[[:space:]]*#' "${ABLATION_ROOT}/training_manifest.tsv" | grep -v '^[[:space:]]*$')
IFS='|' read -r condition run dataset train_seed training_mode <<< "${rows[${SLURM_ARRAY_TASK_ID:?}]}"
data="${ABLATION_ROOT}/datasets/${condition}/data/${dataset}"
out="${ABLATION_ROOT}/models/${condition}/${run}"
test -f "${data}"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
cd "${ROOT}"
echo "[$(date)] ${condition}/${run} (${training_mode}): ${data} -> ${out}"
mode_args=()
if [[ "${training_mode}" == full ]]; then mode_args+=(--full-finetune); fi
python alignment/dpo.py \
  --dataset-path "${data}" \
  "${mode_args[@]}" \
  --flip-percent 0 \
  --flip-seed 42 \
  -i allenai/Olmo-3-1025-7B \
  --remote \
  -o "${out}" \
  --seed "${train_seed}" \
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
