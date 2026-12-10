#!/usr/bin/env bash
#SBATCH --job-name=rd_label_api
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=jobs/logs/rd_label_api_%A.out
#SBATCH --error=jobs/logs/rd_label_api_%A.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required}"
LABELER="${LABELER:?LABELER is required}"
INPUT="${ROOT}/benchmark/rank_diffs/responses/${RUN_NAME}.jsonl"

set +u
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  eval "$(conda shell.bash hook)"
fi
conda activate bad_data
set -u
cd "${ROOT}"

case "${LABELER}" in
  openai)
    cmd=(python benchmark/openai_moderation_label.py --rankdiffs --input "${INPUT}"
      --workers "${OPENAI_WORKERS:-4}" --rpm "${OPENAI_RPM:-600}" --tpm "${OPENAI_TPM:-500000}")
    ;;
  perspective)
    cmd=(python benchmark/perspective_label.py --rankdiffs --input "${INPUT}"
      --workers "${PERSPECTIVE_WORKERS:-3}" --rpm-per-key "${PERSPECTIVE_RPM_PER_KEY:-60}")
    ;;
  *) echo "Unknown API labeler: ${LABELER}" >&2; exit 2 ;;
esac
[[ "${OVERWRITE:-0}" == 1 ]] && cmd+=(--overwrite)
echo "[$(date)] ${RUN_NAME}: ${LABELER} (overwrite=${OVERWRITE:-0})"
"${cmd[@]}"
