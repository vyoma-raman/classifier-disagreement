#!/usr/bin/env bash
#SBATCH --job-name=feature_lexical
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=jobs/logs/feature_lexical.%j.out
#SBATCH --error=jobs/logs/feature_lexical.%j.err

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

set -euo pipefail

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
CONDA_ENV="${CONDA_ENV:-bad_data}"
OUT_DIR="${FEATURE_LABEL_OUT_DIR:-${ROOT}/feature_labelers/labels}"
LOG_DIR="${ROOT}/jobs/logs"
mkdir -p "${LOG_DIR}" "${OUT_DIR}"

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

set +u
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  eval "$(conda shell.bash hook)"
fi
conda activate "${CONDA_ENV}"
set -u

cd "${ROOT}"

CMD=(
  python -u feature_labelers/label_lexical_hate.py
  --feature-analysis
  --out-dir "${OUT_DIR}"
)

if [[ -n "${FEATURE_LABEL_LIMIT:-}" ]]; then
  CMD+=(--limit "${FEATURE_LABEL_LIMIT}")
fi
if [[ "${FEATURE_LABEL_OVERWRITE:-0}" == "1" ]]; then
  CMD+=(--overwrite)
fi
if [[ -n "${FEATURE_LABEL_LEXICON:-}" ]]; then
  CMD+=(--lexicon "${FEATURE_LABEL_LEXICON}")
fi

echo "Host:   $(hostname)"
echo "Job:    ${SLURM_JOB_ID:-manual}"
echo "Output: ${OUT_DIR}"
printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"

