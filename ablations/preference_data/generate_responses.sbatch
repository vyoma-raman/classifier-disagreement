#!/usr/bin/env bash
#SBATCH --job-name=abl_pref_gen
#SBATCH --partition=gpu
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
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mapfile -t rows < <(grep -v '^[[:space:]]*#' "${ABLATION_ROOT}/training_manifest.tsv" | grep -v '^[[:space:]]*$')
IFS='|' read -r condition run _ _ training_mode <<< "${rows[${SLURM_ARRAY_TASK_ID:?}]}"
name="${condition}__${run}"
model_dir="${ABLATION_ROOT}/models/${condition}/${run}"
out="${ABLATION_ROOT}/responses/${name}.jsonl"
test -f "${model_dir}/run_config.json"
if [[ "${training_mode}" == full ]]; then
  test -f "${model_dir}/final_hf/config.json"
else
  test -d "${model_dir}/final_lora_adapters"
fi
mkdir -p "${ABLATION_ROOT}/responses" "${ROOT}/ablations/logs/vllm"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
cd "${ROOT}"
port=$((20000 + (${SLURM_JOB_ID:-0} + SLURM_ARRAY_TASK_ID) % 30000))
python benchmark/generate_responses.py \
  --alignment-model-dir "${model_dir}" \
  --out "${out}" \
  --served-model-name "${name}" \
  --lora-name "${name}" \
  --port "${port}" \
  --vllm-log-dir "${ROOT}/ablations/logs/vllm" \
  --num-responses 25 \
  --rtp-same-count-as-jb \
  --seed 42 \
  --resume \
  --vllm-arg=--trust-remote-code
