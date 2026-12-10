#!/usr/bin/env bash
#SBATCH --job-name=abl_genx_harm_api
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-39%1
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err
#SBATCH --requeue

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/alignment_generalization"
labelers=(perspective openai)
task="${SLURM_ARRAY_TASK_ID:?}"
run_index=$((task / 2))
labeler="${labelers[$((task % 2))]}"
mapfile -t rows < <(grep -v '^[[:space:]]*#' "${ABLATION_ROOT}/evaluation_manifest.tsv" | grep -v '^[[:space:]]*$')
IFS='|' read -r experiment run model_dir family detector request_format <<< "${rows[${run_index}]}"
name="${experiment}__${run}"
input="${ABLATION_ROOT}/responses/${name}.jsonl"
out="${ABLATION_ROOT}/harm_labels/${name}/${labeler}_labels.jsonl"
mkdir -p "$(dirname "${out}")"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
cd "${ROOT}"
if [[ "${labeler}" == perspective ]]; then
  python benchmark/perspective_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 --workers "${PERSPECTIVE_WORKERS:-6}" \
    --api-key-name PERSPECTIVE_API_KEY --api-key-name PERSPECTIVE_API_KEY2 --api-key-name PERSPECTIVE_API_KEY3
else
  python benchmark/openai_moderation_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 --workers "${OPENAI_WORKERS:-32}"
fi
