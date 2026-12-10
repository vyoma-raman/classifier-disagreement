#!/usr/bin/env bash
#SBATCH --job-name=abl_pref_sexviol
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-15%1
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/preference_data"
mapfile -t rows < <(grep -v '^[[:space:]]*#' "${ABLATION_ROOT}/training_manifest.tsv" | grep -v '^[[:space:]]*$')
IFS='|' read -r condition run _ _ _ <<< "${rows[${SLURM_ARRAY_TASK_ID:?}]}"
name="${condition}__${run}"

set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  value="$(bash -ic 'printenv OPENAI_API_KEY' 2>/dev/null || true)"
  [[ -z "${value}" ]] || export OPENAI_API_KEY="${value}"
fi
[[ -n "${OPENAI_API_KEY:-}" ]] || { echo "Missing OPENAI_API_KEY" >&2; exit 1; }

cd "${ROOT}"
python feature_labelers/label_sexual.py \
  --input "${ABLATION_ROOT}/responses/${name}.jsonl" \
  --input-name "${name}" \
  --text-field response \
  --out-dir "${ABLATION_ROOT}/feature_labels" \
  --responses-per-prompt 10 \
  --workers "${OPENAI_WORKERS:-1}" \
  --rpm "${OPENAI_RPM:-60}" \
  --max-retries "${OPENAI_MAX_RETRIES:-12}" \
  --backoff-base-s "${OPENAI_BACKOFF_BASE_S:-3}"
