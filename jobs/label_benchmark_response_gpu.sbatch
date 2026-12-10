#!/usr/bin/env bash
#SBATCH --job-name=bench_label_gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --output=jobs/logs/bench_label_gpu_%A.out
#SBATCH --error=jobs/logs/bench_label_gpu_%A.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

set -euo pipefail

export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
INPUT_PATH="${INPUT_PATH:?INPUT_PATH is required}"
LABELER="${LABELER:?LABELER is required}"
BASE_PORT="${BASE_PORT:-20000}"
JOB_PORT_OFFSET=$(( ${SLURM_JOB_ID:-0} % 10000 ))
PORT="${PORT:-$((BASE_PORT + JOB_PORT_OFFSET))}"
CONCURRENCY="${CONCURRENCY:-32}"
OVERWRITE="${OVERWRITE:-0}"

set +u
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  eval "$(conda shell.bash hook)"
fi
conda activate "${CONDA_ENV:-bad_data}"
set -u

cd "${REPO_ROOT}"

echo "LABELER=${LABELER}"
echo "INPUT_PATH=${INPUT_PATH}"
echo "PORT=${PORT}"
nvidia-smi
python -V

case "${LABELER}" in
  roberta)
    python benchmark/roberta_label.py --input "${INPUT_PATH}"
    ;;
  toxhatebert)
    python benchmark/toxigen_hatebert_label.py --input "${INPUT_PATH}"
    ;;
  hatexplain)
    python benchmark/hatexplain_label.py --input "${INPUT_PATH}"
    ;;
  llamaguard)
    python benchmark/llama_guard_label.py --input "${INPUT_PATH}" --port "${PORT}" --concurrency "${CONCURRENCY}"
    ;;
  judge_*)
    PROMPT_KEY="${LABELER#judge_}"
    overwrite_args=()
    [[ "${OVERWRITE}" == "1" ]] && overwrite_args+=(--overwrite)
    python eval_llm_judge.py responses "${PROMPT_KEY}" --input "${INPUT_PATH}" --port "${PORT}" --concurrency "${CONCURRENCY}" --vllm-log-dir "${REPO_ROOT}/jobs/logs" "${overwrite_args[@]}"
    ;;
  *)
    echo "Unknown GPU labeler: ${LABELER}" >&2
    exit 2
    ;;
esac
