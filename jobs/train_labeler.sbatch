#!/bin/bash
#SBATCH --job-name=identity_labeler
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
#SBATCH --requeue
#SBATCH --output=jobs/logs/train_labeler.%j.out
#SBATCH --error=jobs/logs/train_labeler.%j.err
#SBATCH --signal=B:TERM@60
export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"

JOB_START_TS=$(date +%s)
echo "========================================"
echo "JOB START: $(date)"
echo "========================================"

on_job_exit() {
  status=$?
  end_ts=$(date +%s)
  elapsed=$((end_ts - JOB_START_TS))
  echo "========================================"
  echo "JOB END:   $(date)"
  echo "EXIT CODE: ${status}"
  hours=$((elapsed / 3600))
  minutes=$(((elapsed % 3600) / 60))
  seconds=$((elapsed % 60))
  elapsed_human=$(printf '%02dh:%02dm:%02ds' "${hours}" "${minutes}" "${seconds}")
  echo "ELAPSED:  ${elapsed}s (${elapsed_human})"
  echo "========================================"
  exit "${status}"
}
trap on_job_exit EXIT

set -eo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate bad_data
set -u

python feature_labelers/identity/train_labeler.py --bf16 --gradient-checkpointing
