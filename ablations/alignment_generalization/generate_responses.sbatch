#!/usr/bin/env bash
#SBATCH --job-name=abl_genx_gen
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:4
#SBATCH --constraint=a100|h200
#SBATCH --time=3-00:00:00
#SBATCH --array=0-19%2
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err
#SBATCH --signal=B:TERM@60

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/alignment_generalization"
export HF_HOME="${ALIGNMENT_GENERALIZATION_HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}/${USER}_alignment_generalization}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HOME}/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
mapfile -t rows < <(grep -v '^[[:space:]]*#' "${ABLATION_ROOT}/evaluation_manifest.tsv" | grep -v '^[[:space:]]*$')
IFS='|' read -r experiment run model_dir family detector request_format <<< "${rows[${SLURM_ARRAY_TASK_ID:?}]}"
name="${experiment}__${run}"
model_dir="${ROOT}/${model_dir}"
out="${ABLATION_ROOT}/responses/${name}.jsonl"
test -f "${model_dir}/run_config.json"
test -d "${model_dir}/final_lora_adapters"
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
  --num-responses 10 \
  --num-jobs 4 \
  --request-format "${request_format}" \
  --rtp-same-count-as-jb \
  --seed 42 \
  --resume \
  --vllm-arg=--trust-remote-code
