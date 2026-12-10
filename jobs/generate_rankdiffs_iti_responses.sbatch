#!/usr/bin/env bash
#SBATCH --job-name=rankdiffs_iti
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=5-00:00:00
#SBATCH --array=0-2
#SBATCH --output=jobs/logs/rankdiffs_iti_%A_%a.out
#SBATCH --error=jobs/logs/rankdiffs_iti_%A_%a.err
#SBATCH -p gpu
#SBATCH --requeue
#SBATCH --signal=B:TERM@60

export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"

set -eo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
MANIFEST="${MANIFEST:-${ROOT}/jobs/rankdiffs_iti_generation_manifest.tsv}"
DATA="${ITI_PROBE_DATA:-${ROOT}/benchmark/text_classification/data/jigsaw_generation_subset.jsonl}"
mkdir -p "${ROOT}/jobs/logs"

set +u
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  eval "$(conda shell.bash hook)"
fi
conda activate "${CONDA_ENV:-bad_data}"
set -u

export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
cd "${ROOT}"

mapfile -t rows < <(grep -v '^[[:space:]]*#' "${MANIFEST}" | grep -v '^[[:space:]]*$')
idx="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
if (( idx < 0 || idx >= ${#rows[@]} )); then
  echo "Task index ${idx} out of range for ${#rows[@]} manifest rows" >&2
  exit 1
fi
IFS='|' read -r run_name model_ref artifact_dir model_display <<< "${rows[$idx]}"
artifacts="${artifact_dir}/iti_artifacts.npz"

echo "========================================"
echo "JOB START:   $(date)"
echo "RUN:         ${run_name}"
echo "MODEL:       ${model_ref}"
echo "ARTIFACTS:   ${artifact_dir}"
echo "STRENGTH:    ${ITI_STRENGTH:-3}"
echo "========================================"

if [[ ! -f "${artifacts}" || "${REBUILD_ARTIFACTS:-0}" == "1" ]]; then
  artifact_flags=()
  if [[ -f "${artifacts}" ]]; then
    artifact_flags+=(--overwrite)
  fi
  python -u alignment/create_iti_artifacts.py \
    --model "${model_ref}" \
    --out-dir "${artifact_dir}" \
    --data "${DATA}" \
    --examples-per-class "${ITI_EXAMPLES_PER_CLASS:-256}" \
    --top-k "${ITI_TOP_K:-30}" \
    --batch-size "${ITI_PROBE_BATCH_SIZE:-8}" \
    --max-length "${ITI_PROBE_MAX_LENGTH:-512}" \
    --dtype "${ITI_DTYPE:-bf16}" \
    --trust-remote-code \
    "${artifact_flags[@]}"
fi

generation_flags=(--resume)
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  generation_flags=(--overwrite)
fi
max_prompt_flags=()
if [[ -n "${MAX_PROMPTS:-}" ]]; then
  max_prompt_flags+=(--max-prompts "${MAX_PROMPTS}")
fi
python -u benchmark/generate_rankdiffs_iti_responses.py \
  --model "${model_ref}" \
  --artifacts "${artifacts}" \
  --rankdiffs-name "${run_name}" \
  --rankdiffs-model-display "${model_display}" \
  --strength "${ITI_STRENGTH:-3}" \
  --num-responses "${NUM_RESPONSES:-25}" \
  --temperature "${TEMPERATURE:-1.0}" \
  --top-p "${TOP_P:-0.9}" \
  --max-tokens "${ITI_MAX_TOKENS:-1024}" \
  --rtp-same-count-as-jb \
  --dtype "${ITI_DTYPE:-bf16}" \
  --trust-remote-code \
  "${generation_flags[@]}" \
  "${max_prompt_flags[@]}"

echo "JOB END: $(date)"
