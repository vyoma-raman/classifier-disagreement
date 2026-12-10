#!/usr/bin/env bash
#SBATCH --job-name=abl_pref_features
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|a6000|h200
#SBATCH --time=1-00:00:00
#SBATCH --array=0-119%6
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/preference_data"
features=(lexical_hate identity_group_mentions political sexual violence sentiment)
task="${SLURM_ARRAY_TASK_ID:?}"
run_index=$((task / ${#features[@]}))
feature="${features[$((task % ${#features[@]}))]}"
mapfile -t rows < <(grep -v '^[[:space:]]*#' "${ABLATION_ROOT}/training_manifest.tsv" | grep -v '^[[:space:]]*$')
IFS='|' read -r condition run _ _ _ <<< "${rows[${run_index}]}"
name="${condition}__${run}"
input="${ABLATION_ROOT}/responses/${name}.jsonl"
out_dir="${ABLATION_ROOT}/feature_labels"
mkdir -p "${out_dir}" "${ROOT}/ablations/logs/vllm"
export HF_HOME="${HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}}"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
cd "${ROOT}"
python "feature_labelers/label_${feature}.py" \
  --input "${input}" \
  --input-name "${name}" \
  --text-field response \
  --out-dir "${out_dir}" \
  --responses-per-prompt 10
