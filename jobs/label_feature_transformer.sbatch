#!/usr/bin/env bash
#SBATCH --job-name=feature_sentiment
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-100
#SBATCH --output=jobs/logs/feature_sentiment.%A_%a.out
#SBATCH --error=jobs/logs/feature_sentiment.%A_%a.err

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

export HF_HOME="${HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export TOKENIZERS_PARALLELISM=false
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

SOURCE_COUNT=$(python - <<'PYSOURCES'
import sys
sys.path.insert(0, 'feature_labelers')
import feature_label_common as common
print(len(common.feature_analysis_sources()))
PYSOURCES
)

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if ! [[ "${TASK_ID}" =~ ^[0-9]+$ ]]; then
  echo "Invalid source task id: ${TASK_ID}" >&2
  exit 1
fi
if (( TASK_ID >= SOURCE_COUNT )); then
  echo "Task ${TASK_ID} has no feature-analysis source (${SOURCE_COUNT} available); skipping."
  exit 0
fi

SOURCE_INDEX="${TASK_ID}"
SOURCE_DESC=$(python - "${SOURCE_INDEX}" <<'PYSOURCE'
import sys
sys.path.insert(0, 'feature_labelers')
import feature_label_common as common
source = common.feature_analysis_sources()[int(sys.argv[1])]
print(f"{source.group}/{source.name} {source.path}")
PYSOURCE
)

CMD=(
  python -u feature_labelers/label_sentiment.py
  --feature-analysis
  --feature-analysis-source-index "${SOURCE_INDEX}"
  --out-dir "${OUT_DIR}"
)

if [[ -n "${FEATURE_LABEL_LIMIT:-}" ]]; then
  CMD+=(--limit "${FEATURE_LABEL_LIMIT}")
fi
if [[ "${FEATURE_LABEL_OVERWRITE:-0}" == "1" ]]; then
  CMD+=(--overwrite)
fi
if [[ -n "${FEATURE_LABEL_BATCH_SIZE:-}" ]]; then
  CMD+=(--batch-size "${FEATURE_LABEL_BATCH_SIZE}")
fi
if [[ -n "${FEATURE_LABEL_DEVICE_MAP:-}" ]]; then
  CMD+=(--device-map "${FEATURE_LABEL_DEVICE_MAP}")
fi
if [[ -n "${FEATURE_LABEL_TORCH_DTYPE:-}" ]]; then
  CMD+=(--torch-dtype "${FEATURE_LABEL_TORCH_DTYPE}")
fi

echo "Host:         $(hostname)"
echo "Job:          ${SLURM_JOB_ID:-manual}"
echo "Array task:   ${TASK_ID}/${SOURCE_COUNT}"
echo "Source index: ${SOURCE_INDEX}/${SOURCE_COUNT}"
echo "Source:       ${SOURCE_DESC}"
echo "Output:       ${OUT_DIR}"
printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"

