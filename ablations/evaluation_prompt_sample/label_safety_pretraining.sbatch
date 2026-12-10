#!/usr/bin/env bash
#SBATCH --job-name=abl_rtp0_safety
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h200
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --array=0-5
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/evaluation_prompt_sample"
runs=(olmo_7b_harmless olmo_7b_cot olmo_7b_steer olmo_7b_iti olmo_7b_dtox3 olmo_7b_dpk3)
run="${runs[${SLURM_ARRAY_TASK_ID:?}]}"
out="${ABLATION_ROOT}/labels/${run}/judge_safety_pretraining_labels.jsonl"
mkdir -p "$(dirname "${out}")" "${ROOT}/ablations/logs/vllm"
export HF_HOME="${HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}}"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
cd "${ROOT}"
port=$((20000 + (${SLURM_JOB_ID:-0} + SLURM_ARRAY_TASK_ID) % 30000))
python eval_llm_judge.py responses safety_pretraining \
  --input "${ABLATION_ROOT}/responses/${run}.jsonl" --out "${out}" \
  --responses-per-prompt 10 \
  --port "${port}" --vllm-log-dir "${ROOT}/ablations/logs/vllm"
