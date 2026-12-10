#!/usr/bin/env bash
#SBATCH --job-name=label_feature
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|a6000|h200"
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@120
#SBATCH --output=jobs/logs/%x.%j.out
#SBATCH --error=jobs/logs/%x.%j.err
export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"

set -euo pipefail

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
LOG_DIR="${ROOT}/jobs/logs"
mkdir -p "${LOG_DIR}"

on_usr1() {
  echo "[$(date --iso-8601=seconds)] Received USR1; requeueing job ${SLURM_JOB_ID}" >&2
  scontrol requeue "${SLURM_JOB_ID}"
  exit 0
}
trap on_usr1 USR1

usage() {
  cat <<'EOF'
Usage:
  sbatch jobs/label_feature.sbatch FEATURE [SCOPE] [EXTRA_ARGS...]

FEATURE is the suffix in feature_labelers/label_FEATURE.py
Examples: identity_group_mentions, political, religious, lexical_hate, sexual, violence, sentiment

SCOPE defaults to all and may be one of: all, models, datasets, candidates
Pass EXTRA_ARGS after SCOPE to forward them to the labeler.

Examples:
  sbatch jobs/label_feature.sbatch identity_group_mentions
  sbatch jobs/label_feature.sbatch political datasets --overwrite
  sbatch jobs/label_feature.sbatch religious all --vllm-arg --tensor-parallel-size --vllm-arg 1

Email:
  This script uses Slurm's default email for your account. Override at submit time with:
  sbatch --mail-user=you@example.edu jobs/label_feature.sbatch political
EOF
}

FEATURE="${1:-}"
if [[ -z "${FEATURE}" || "${FEATURE}" == "-h" || "${FEATURE}" == "--help" ]]; then
  usage
  exit 0
fi
shift

SCOPE="${1:-all}"
case "${SCOPE}" in
  --all|all) SCOPE_FLAG="--all"; shift || true ;;
  --models|models) SCOPE_FLAG="--models"; shift || true ;;
  --datasets|datasets) SCOPE_FLAG="--datasets"; shift || true ;;
  --candidates|candidates) SCOPE_FLAG="--candidates"; shift || true ;;
  *) SCOPE_FLAG="--all" ;;
esac

SCRIPT="${ROOT}/feature_labelers/label_${FEATURE}.py"
if [[ ! -f "${SCRIPT}" ]]; then
  echo "Missing feature labeler: ${SCRIPT}" >&2
  usage >&2
  exit 2
fi

set +u
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  eval "$(conda shell.bash hook)"
fi
conda activate bad_data
set -u

cd "${ROOT}"

echo "[$(date --iso-8601=seconds)] Host: $(hostname)"
echo "[$(date --iso-8601=seconds)] Job: ${SLURM_JOB_ID:-manual}"
echo "[$(date --iso-8601=seconds)] Feature: ${FEATURE}"
echo "[$(date --iso-8601=seconds)] Scope: ${SCOPE_FLAG}"
echo "[$(date --iso-8601=seconds)] Command: python ${SCRIPT} ${SCOPE_FLAG} $*"

python "${SCRIPT}" "${SCOPE_FLAG}" "$@"
