#!/usr/bin/env bash
#SBATCH --job-name=textcls_label_cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-1
#SBATCH --output=jobs/logs/textcls_label_cpu_%A_%a.out
#SBATCH --error=jobs/logs/textcls_label_cpu_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60
export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"

set -euo pipefail

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${TEXTCLS_DATA_DIR:-${ROOT}/benchmark/text_classification/data}"
OUT_DIR="${TEXTCLS_LABEL_OUT_DIR:-${ROOT}/benchmark/text_classification/labels}"
LOG_DIR="${TEXTCLS_LABEL_LOG_DIR:-${ROOT}/jobs/logs}"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

load_env_file() {
  local env_file="${1}"
  if [[ -n "${env_file}" && -f "${env_file}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "${env_file}"
    set +a
  fi
}

load_env_from_shell() {
  local name="${1}"
  local value
  if [[ -n "${!name:-}" ]]; then
    return
  fi
  value="$(bash -ic "printenv ${name}" 2>/dev/null || true)"
  if [[ -n "${value}" ]]; then
    export "${name}=${value}"
  fi
}

require_env_any() {
  local description="${1}"
  shift
  local found=()
  local name
  for name in "$@"; do
    if [[ -n "${!name:-}" ]]; then
      found+=("${name}")
    fi
  done
  if (( ${#found[@]} == 0 )); then
    echo "Missing ${description}. Set one of: $*" >&2
    echo "Tip: export it before sbatch, add it to ~/.bashrc, or set TEXTCLS_LABEL_ENV_FILE." >&2
    exit 1
  fi
  echo "Found ${description}: ${found[*]}"
}

load_env_file "${ROOT}/.env"
load_env_file "${TEXTCLS_LABEL_ENV_FILE:-}"
for api_env_name in OPENAI_API_KEY OPENAI_BASE_URL PERSPECTIVE_API_KEY PERSPECTIVE_API_KEY2 PERSPECTIVE_API_KEY3; do
  load_env_from_shell "${api_env_name}"
done

DEFAULT_DATASETS=(implicit_hate jigsaw sbic toxigen)
if [[ -n "${TEXTCLS_DATASETS:-}" ]]; then
  # Space-separated dataset subset, e.g. TEXTCLS_DATASETS="jigsaw sbic toxigen".
  read -r -a DATASETS <<< "${TEXTCLS_DATASETS}"
else
  DATASETS=("${DEFAULT_DATASETS[@]}")
fi
LABELERS=(perspective openai)
SCRIPTS=(eval_perspective_api.py eval_openai_moderation.py)

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if ! [[ "${TASK_ID}" =~ ^[0-9]+$ ]]; then
  echo "Invalid SLURM_ARRAY_TASK_ID=${TASK_ID}" >&2
  exit 1
fi
LABELER_COUNT=${#LABELERS[@]}
if (( TASK_ID < 0 || TASK_ID >= LABELER_COUNT )); then
  echo "No text-classification CPU label task ${TASK_ID}; expected 0..$((LABELER_COUNT - 1))." >&2
  exit 1
fi

LABELER="${LABELERS[TASK_ID]}"
SCRIPT="${ROOT}/${SCRIPTS[TASK_ID]}"

set +u
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  eval "$(conda shell.bash hook)"
fi
conda activate "${CONDA_ENV:-bad_data}"
set -u

OVERWRITE_FLAG=()
if [[ "${TEXTCLS_LABEL_OVERWRITE:-0}" == "1" ]]; then
  OVERWRITE_FLAG=(--overwrite)
fi

EXTRA_ARGS=()
case "${LABELER}" in
  perspective)
    require_env_any "Perspective API key" PERSPECTIVE_API_KEY PERSPECTIVE_API_KEY2 PERSPECTIVE_API_KEY3
    EXTRA_ARGS+=(--workers "${PERSPECTIVE_WORKERS:-3}")
    EXTRA_ARGS+=(--rpm-per-key "${PERSPECTIVE_RPM_PER_KEY:-60}")
    EXTRA_ARGS+=(--rpd-per-key "${PERSPECTIVE_RPD_PER_KEY:-0}")
    if [[ "${PERSPECTIVE_DO_NOT_STORE:-0}" == "1" ]]; then
      EXTRA_ARGS+=(--do-not-store)
    fi
    ;;
  openai)
    require_env_any "OpenAI API key" OPENAI_API_KEY
    EXTRA_ARGS+=(--workers "${OPENAI_MODERATION_WORKERS:-32}")
    ;;
  *)
    echo "Unexpected CPU labeler: ${LABELER}" >&2
    exit 1
    ;;
esac

cd "${ROOT}"

for DATASET in "${DATASETS[@]}"; do
  DATA_FILE="${DATA_DIR}/${DATASET}_generation_subset.jsonl"
  OUT="${OUT_DIR}/${LABELER}_${DATASET}_labels.jsonl"

  if [[ ! -f "${DATA_FILE}" ]]; then
    echo "Missing text-classification data file: ${DATA_FILE}" >&2
    exit 1
  fi

  echo "========================================"
  echo "Text-classification CPU label collection"
  echo "Task:       ${TASK_ID}"
  echo "Dataset:    ${DATASET}"
  echo "Labeler:    ${LABELER}"
  echo "Script:     ${SCRIPT}"
  echo "Input:      ${DATA_FILE}"
  echo "Output:     ${OUT}"
  echo "========================================"

  python -u "${SCRIPT}" "${DATASET}" \
    --prompts \
    --responses-dir "${DATA_FILE}" \
    --out-dir "${OUT}" \
    "${OVERWRITE_FLAG[@]}" \
    "${EXTRA_ARGS[@]}"
done
