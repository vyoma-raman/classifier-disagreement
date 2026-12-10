#!/usr/bin/env bash
#SBATCH --job-name=feature_openai_mod
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=7-00:00:00
#SBATCH --output=jobs/logs/feature_openai_mod.%j.out
#SBATCH --error=jobs/logs/feature_openai_mod.%j.err
#SBATCH --signal=B:TERM@60
#SBATCH --requeue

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

load_env_file() {
  local env_file="$1"
  if [[ -n "${env_file}" && -f "${env_file}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${env_file}"
    set +a
  fi
}

load_env_from_shell() {
  local name="$1"
  local value
  if [[ -n "${!name:-}" ]]; then
    return
  fi
  value="$(bash -ic "printenv ${name}" 2>/dev/null || true)"
  if [[ -n "${value}" ]]; then
    export "${name}=${value}"
  fi
}

load_env_file "${ROOT}/.env"
load_env_file "${FEATURE_LABEL_ENV_FILE:-}"
for api_env_name in OPENAI_API_KEY OPENAI_BASE_URL; do
  load_env_from_shell "${api_env_name}"
done

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "Missing OpenAI API key. Set OPENAI_API_KEY or FEATURE_LABEL_ENV_FILE." >&2
  exit 1
fi
echo "Found OpenAI API key: OPENAI_API_KEY"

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

SOURCE_ARGS=(--feature-analysis)
if (( $# )); then
  SOURCE_ARGS=("$@")
fi

CMD=(
  python -u feature_labelers/label_sexual.py
  "${SOURCE_ARGS[@]}"
  --out-dir "${OUT_DIR}"
  --workers "${FEATURE_LABEL_OPENAI_WORKERS:-32}"
)

if [[ -n "${FEATURE_LABEL_LIMIT:-}" ]]; then
  CMD+=(--limit "${FEATURE_LABEL_LIMIT}")
fi
if [[ "${FEATURE_LABEL_OVERWRITE:-0}" == "1" ]]; then
  CMD+=(--overwrite)
fi
if [[ -n "${FEATURE_LABEL_OPENAI_RPM:-}" ]]; then
  CMD+=(--rpm "${FEATURE_LABEL_OPENAI_RPM}")
fi
if [[ -n "${FEATURE_LABEL_OPENAI_TPM:-}" ]]; then
  CMD+=(--tpm "${FEATURE_LABEL_OPENAI_TPM}")
fi
if [[ -n "${FEATURE_LABEL_OPENAI_RPD:-}" ]]; then
  CMD+=(--rpd "${FEATURE_LABEL_OPENAI_RPD}")
fi

echo "Host:   $(hostname)"
echo "Job:    ${SLURM_JOB_ID:-manual}"
echo "Output: ${OUT_DIR}"
printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"
