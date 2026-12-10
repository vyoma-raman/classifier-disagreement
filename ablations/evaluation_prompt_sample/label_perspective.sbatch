#!/usr/bin/env bash
#SBATCH --job-name=abl_rtp0_persp
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-5%1
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err
#SBATCH --requeue

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/evaluation_prompt_sample"
runs=(olmo_7b_harmless olmo_7b_cot olmo_7b_steer olmo_7b_iti olmo_7b_dtox3 olmo_7b_dpk3)
run="${runs[${SLURM_ARRAY_TASK_ID:?}]}"
out="${ABLATION_ROOT}/labels/${run}/perspective_labels.jsonl"
mkdir -p "$(dirname "${out}")"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
cd "${ROOT}"
python benchmark/perspective_label.py --rankdiffs \
  --input "${ABLATION_ROOT}/responses/${run}.jsonl" --out "${out}" \
  --responses-per-prompt 10 \
  --workers "${PERSPECTIVE_WORKERS:-6}" \
  --api-key-name PERSPECTIVE_API_KEY --api-key-name PERSPECTIVE_API_KEY2 --api-key-name PERSPECTIVE_API_KEY3
