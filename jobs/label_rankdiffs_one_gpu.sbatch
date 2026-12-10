#!/usr/bin/env bash
#SBATCH --job-name=rd_label_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --output=jobs/logs/rd_label_gpu_%A.out
#SBATCH --error=jobs/logs/rd_label_gpu_%A.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required}"
LABELER="${LABELER:?LABELER is required}"
INPUT="${ROOT}/benchmark/rank_diffs/responses/${RUN_NAME}.jsonl"
PORT="$((20000 + ${SLURM_JOB_ID:-0} % 30000))"
VLLM_LOG_DIR="${ROOT}/jobs/logs/llm_judge_${SLURM_JOB_ID:-local}"

export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export PYTHONUNBUFFERED=1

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
mkdir -p "${VLLM_LOG_DIR}"

cmd=()
case "${LABELER}" in
  llamaguard) cmd=(python benchmark/llama_guard_label.py --rankdiffs --input "${INPUT}" --port "${PORT}") ;;
  roberta) cmd=(python benchmark/roberta_label.py --rankdiffs --input "${INPUT}") ;;
  hatexplain) cmd=(python benchmark/hatexplain_label.py --rankdiffs --input "${INPUT}") ;;
  toxhatebert) cmd=(python benchmark/toxigen_hatebert_label.py --rankdiffs --input "${INPUT}") ;;
  judge_*)
    cmd=(python eval_llm_judge.py responses "${LABELER#judge_}" --input "${INPUT}"
      --out-dir "${ROOT}/benchmark/rank_diffs/labels" --port "${PORT}"
      --concurrency "${CONCURRENCY:-32}" --poll-timeout-s "${POLL_TIMEOUT_S:-1800}"
      --vllm-log-dir "${VLLM_LOG_DIR}")
    ;;
  *) echo "Unknown GPU labeler: ${LABELER}" >&2; exit 2 ;;
esac
[[ "${OVERWRITE:-0}" == 1 ]] && cmd+=(--overwrite)
echo "[$(date)] ${RUN_NAME}: ${LABELER} (overwrite=${OVERWRITE:-0})"
"${cmd[@]}"
