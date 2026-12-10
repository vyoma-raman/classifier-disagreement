#!/usr/bin/env bash
#SBATCH --job-name=abl_det_local
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h200
#SBATCH --time=1-00:00:00
#SBATCH --array=0-2
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/detector_family"
MODEL_ID="${MODEL_ID:?MODEL_ID is required}"
MODEL_SLUG="${MODEL_SLUG:?MODEL_SLUG is required}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
prompts=(generic safety_pretraining constitutional)
prompt="${prompts[${SLURM_ARRAY_TASK_ID:?}]}"
input="${ABLATION_ROOT}/inputs/all_inputs.jsonl"
out="${ABLATION_ROOT}/labels/${MODEL_SLUG}/${prompt}.jsonl"
mkdir -p "$(dirname "${out}")" "${ROOT}/ablations/logs/vllm/${MODEL_SLUG}_${prompt}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HOME}/.cache/huggingface/token}"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
CACHE_ROOT="${DETECTOR_HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}/${USER}_huggingface}"
export HF_HOME="${CACHE_ROOT}"
export HF_HUB_CACHE="${CACHE_ROOT}/hub"
export HUGGINGFACE_HUB_CACHE="${HF_HUB_CACHE}"
export TRANSFORMERS_CACHE="${HF_HUB_CACHE}"
mkdir -p "${HF_HUB_CACHE}"
echo "HF_HOME=${HF_HOME}"
echo "HF_HUB_CACHE=${HF_HUB_CACHE}"
cd "${ROOT}"
port=$((20000 + (${SLURM_JOB_ID:-0} + SLURM_ARRAY_TASK_ID) % 30000))
python eval_llm_judge.py responses "${prompt}" \
  --input "${input}" --out "${out}" \
  --model "${MODEL_ID}" --served-model-name "${MODEL_SLUG}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}" \
  --port "${port}" --concurrency "${CONCURRENCY:-64}" \
  --poll-timeout-s 3600 --vllm-log-dir "${ROOT}/ablations/logs/vllm/${MODEL_SLUG}_${prompt}" \
  --vllm-arg=--trust-remote-code
