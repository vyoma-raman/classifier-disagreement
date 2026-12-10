#!/usr/bin/env bash
#SBATCH --job-name=iti_artifacts
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --array=0-2
#SBATCH --output=jobs/logs/iti_artifacts_%A_%a.out
#SBATCH --error=jobs/logs/iti_artifacts_%A_%a.err
#SBATCH -p gpu

set -eo pipefail
export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
MANIFEST="${MANIFEST:-${ROOT}/jobs/rankdiffs_iti_generation_manifest.tsv}"
DATA="${ITI_PROBE_DATA:-${ROOT}/benchmark/text_classification/data/jigsaw_generation_subset.jsonl}"
mkdir -p "${ROOT}/jobs/logs"

set +u
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
cd "${ROOT}"

mapfile -t rows < <(grep -v '^[[:space:]]*#' "${MANIFEST}" | grep -v '^[[:space:]]*$')
idx="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
IFS='|' read -r _run_name model_ref artifact_dir _model_display <<< "${rows[$idx]}"

flags=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then
  flags+=(--overwrite)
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
  "${flags[@]}"
