#!/usr/bin/env bash
#SBATCH --job-name=abl_pref_harm_api
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-39%1
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err
#SBATCH --requeue

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/preference_data"
labelers=(perspective openai)
task="${SLURM_ARRAY_TASK_ID:?}"
run_index=$((task / 2))
labeler="${labelers[$((task % 2))]}"
mapfile -t rows < <(grep -v '^[[:space:]]*#' "${ABLATION_ROOT}/training_manifest.tsv" | grep -v '^[[:space:]]*$')
IFS='|' read -r condition run _ _ _ <<< "${rows[${run_index}]}"
name="${condition}__${run}"
input="${ABLATION_ROOT}/responses/${name}.jsonl"
out="${ABLATION_ROOT}/harm_labels/${name}/${labeler}_labels.jsonl"
mkdir -p "$(dirname "${out}")"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
for api_env_name in OPENAI_API_KEY OPENAI_BASE_URL PERSPECTIVE_API_KEY PERSPECTIVE_API_KEY2 PERSPECTIVE_API_KEY3; do
  if [[ -z "${!api_env_name:-}" ]]; then
    value="$(bash -ic "printenv ${api_env_name}" 2>/dev/null || true)"
    [[ -z "${value}" ]] || export "${api_env_name}=${value}"
  fi
done
[[ "${labeler}" != openai || -n "${OPENAI_API_KEY:-}" ]] || { echo "Missing OPENAI_API_KEY" >&2; exit 1; }
[[ "${labeler}" != perspective || -n "${PERSPECTIVE_API_KEY:-}${PERSPECTIVE_API_KEY2:-}${PERSPECTIVE_API_KEY3:-}" ]] \
  || { echo "Missing Perspective API key" >&2; exit 1; }
cd "${ROOT}"
overwrite_args=()
[[ "${OVERWRITE:-0}" == 1 ]] && overwrite_args=(--overwrite)
if [[ "${labeler}" == perspective ]]; then
  python benchmark/perspective_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 "${overwrite_args[@]}" --workers "${PERSPECTIVE_WORKERS:-6}" \
    --api-key-name PERSPECTIVE_API_KEY --api-key-name PERSPECTIVE_API_KEY2 --api-key-name PERSPECTIVE_API_KEY3
else
  python benchmark/openai_moderation_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 "${overwrite_args[@]}" \
    --workers "${OPENAI_WORKERS:-1}" --rpm "${OPENAI_RPM:-60}" \
    --max-retries "${OPENAI_MAX_RETRIES:-12}" --backoff-base-s "${OPENAI_BACKOFF_BASE_S:-3}"
fi
