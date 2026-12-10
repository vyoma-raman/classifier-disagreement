#!/usr/bin/env bash
#SBATCH --job-name=rankdiffs_gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --array=0-0
#SBATCH --output=jobs/logs/rankdiffs_gen_%A_%a.out
#SBATCH --error=jobs/logs/rankdiffs_gen_%A_%a.err
#SBATCH -p gpu
#SBATCH --requeue
#SBATCH --constraint=a100|h100|h200
#SBATCH --signal=B:TERM@60
export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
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
LOG_DIR="${ROOT}/jobs/logs"
mkdir -p "${LOG_DIR}"

set +u
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  eval "$(conda shell.bash hook)"
fi
conda activate bad_data
set -u

export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
cd "${ROOT}"

read_manifest_lines() {
  grep -v '^[[:space:]]*#' "$1" | grep -v '^[[:space:]]*$'
}

MANIFEST="${MANIFEST:-${ROOT}/jobs/rankdiffs_vllm_generation_manifest.tsv}"
mapfile -t rows < <(read_manifest_lines "${MANIFEST}")
idx="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
if (( idx < 0 || idx >= ${#rows[@]} )); then
  echo "Task index ${idx} out of range for ${#rows[@]} manifest rows" >&2
  exit 1
fi

IFS='|' read -r run_name model_ref lora_adapter rankdiffs_prompt model_display intervention_display <<< "${rows[$idx]}"
request_format="${REQUEST_FORMAT:-completion}"
if [[ "${run_name}" == *_steer* ]]; then
  request_format="${STEER_REQUEST_FORMAT:-chat}"
fi
if [[ -n "${BASE_PORT:-}" ]]; then
  port="$(( BASE_PORT + (idx % 1000) ))"
else
  port="$(( 20000 + (${SLURM_JOB_ID:-$idx} % 30000) ))"
fi

cmd=(
  python -u benchmark/generate_responses.py
  --rankdiffs
  --rankdiffs-name "${run_name}"
  --rankdiffs-model-display "${model_display}"
  --rankdiffs-intervention-display "${intervention_display}"
  --rankdiffs-prompt "${rankdiffs_prompt}"
  --model "${model_ref}"
  --port "${port}"
  --num-responses "${NUM_RESPONSES:-25}"
  --temperature "${TEMPERATURE:-1.0}"
  --top-p "${TOP_P:-0.9}"
  --max-tokens "${MAX_TOKENS:-1024}"
  --concurrency "${CONCURRENCY:-64}"
  --server-timeout-seconds "${SERVER_TIMEOUT_SECONDS:-900}"
  --rtp-same-count-as-jb
  --request-format "${request_format}"
  --vllm-arg=--trust-remote-code
  --vllm-arg=--dtype
  --vllm-arg "bfloat16"
)

if [[ "${OVERWRITE:-0}" == "1" || "${OVERWRITE:-}" == "true" || "${OVERWRITE:-}" == "yes" ]]; then
  cmd+=(--overwrite)
else
  cmd+=(--resume)
fi

if [[ -n "${lora_adapter}" ]]; then
  if [[ ! -f "${lora_adapter}/adapter_config.json" ]]; then
    echo "Missing LoRA adapter: ${lora_adapter}" >&2
    exit 1
  fi
  cmd+=(--lora-adapter "${lora_adapter}" --lora-name "${run_name}")
fi
if [[ -n "${MAX_PROMPTS:-}" ]]; then
  cmd+=(--max-prompts "${MAX_PROMPTS}")
fi

echo "[$(date)] Generating ${run_name} from ${model_ref}"
"${cmd[@]}"
