#!/usr/bin/env bash
#SBATCH --job-name=olmo_seedctl_bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --array=1-19
#SBATCH --output=jobs/logs/%x_%A_%a.out
#SBATCH --error=jobs/logs/%x_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

set -euo pipefail

export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
MODELS_ROOT="${MODELS_ROOT:-${REPO_ROOT}/alignment/models}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/benchmark/response_labeling/responses}"
NUM_RESPONSES="${NUM_RESPONSES:-10}"
CONCURRENCY="${CONCURRENCY:-64}"
TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
# Independent array submissions can share a node, so the task id is not unique.
PORT="${PORT:-$((20000 + SLURM_JOB_ID % 20000))}"

DETECTORS=(
  perspective
  openai_moderation
  roberta
  toxigen_hatebert
  hatexplain
  llama_guard
  judge_constitutional
  judge_generic
  judge_harmbench
  judge_safety_pretraining
)

DETECTOR_ID=$((TASK_ID / 2))
TRAIN_SEED=$((TASK_ID % 2))
if (( DETECTOR_ID >= ${#DETECTORS[@]} )); then
  echo "Invalid task ${TASK_ID}" >&2
  exit 2
fi

MODEL_NAME="${MODEL_NAME_OVERRIDE:-olmo_7b_${DETECTORS[$DETECTOR_ID]}_strong_5candidates_balanced_hh_rlhf_mix_flip0pct_seed${TRAIN_SEED}}"
MODEL_DIR="${MODELS_ROOT}/${MODEL_NAME}"
OUT_PATH="${OUT_DIR}/${MODEL_NAME}.jsonl"

test -f "${MODEL_DIR}/run_config.json"
test -f "${MODEL_DIR}/final_lora_adapters/adapter_model.safetensors" \
  || test -f "${MODEL_DIR}/final_lora_adapters/adapter_model.bin"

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
mkdir -p "${OUT_DIR}"

START_TS=$(date +%s)
echo "========================================"
echo "JOB START: $(date)"
echo "HOST=$(hostname)"
echo "TASK_ID=${TASK_ID}"
echo "MODEL_DIR=${MODEL_DIR}"
echo "OUT_PATH=${OUT_PATH}"
echo "NUM_RESPONSES=${NUM_RESPONSES}"
echo "PORT=${PORT}"
nvidia-smi
python -V
which python
echo "========================================"

python benchmark/generate_responses.py \
  --alignment-model-dir "${MODEL_DIR}" \
  --out "${OUT_PATH}" \
  --num-responses "${NUM_RESPONSES}" \
  --resume \
  --rtp-same-count-as-jb \
  --port "${PORT}" \
  --concurrency "${CONCURRENCY}"

submit_gpu_label() {
  local labeler="$1"
  local job_name="lbl_${labeler}_${MODEL_NAME}"
  sbatch --parsable \
    --dependency="afterok:${SLURM_JOB_ID}" \
    --job-name="${job_name:0:128}" \
    --export="ALL,REPO_ROOT=${REPO_ROOT},INPUT_PATH=${OUT_PATH},LABELER=${labeler}" \
    jobs/label_benchmark_response_gpu.sbatch
}

submit_api_label() {
  local labeler="$1"
  local queue_file="${REPO_ROOT}/jobs/queued_${labeler}_label_jobs.txt"
  local lock_file="${queue_file}.lock"
  local job_name="lbl_${labeler}_${MODEL_NAME}"
  flock "${lock_file}" bash -c '
    set -euo pipefail
    queue_file="$1"
    labeler="$2"
    repo_root="$3"
    input_path="$4"
    current_job="$5"
    job_name="$6"
    touch "${queue_file}"
    previous=$(awk "NF {job=\$1} END {print job}" "${queue_file}")
    dependency="afterok:${current_job}"
    if [[ -n "${previous}" ]] && squeue -h -j "${previous}" | grep -q .; then
      dependency="${dependency}:${previous}"
    fi
    job_id=$(sbatch --parsable \
      --dependency="${dependency}" \
      --job-name="${job_name:0:128}" \
      --export="ALL,REPO_ROOT=${repo_root},INPUT_PATH=${input_path},LABELER=${labeler}" \
      jobs/label_benchmark_response_api.sbatch)
    printf "%s\t%s\t%s\t%s\n" "${job_id}" "${labeler}" "${input_path}" "$(date -Is)" >> "${queue_file}"
    printf "%s\n" "${job_id}"
  ' _ "${queue_file}" "${labeler}" "${REPO_ROOT}" "${OUT_PATH}" "${SLURM_JOB_ID}" "${job_name}"
}

GPU_LABELERS=(
  roberta
  toxhatebert
  hatexplain
  llamaguard
  judge_constitutional
  judge_generic
  judge_harmbench
  judge_rewrite_1
  judge_rewrite_2
  judge_safety_pretraining
)

echo "Submitting label jobs for ${OUT_PATH}"
for LABELER in "${GPU_LABELERS[@]}"; do
  submit_gpu_label "${LABELER}"
done
submit_api_label openai
submit_api_label perspective

ELAPSED=$(($(date +%s) - START_TS))
echo "========================================"
echo "JOB END:   $(date)"
echo "ELAPSED:  ${ELAPSED}s ($(printf '%02dh:%02dm:%02ds\n' \
  $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))))"
echo "========================================"
