#!/usr/bin/env bash
#SBATCH --job-name=feature_vllm
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint="a100|h200"
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --array=0-80
#SBATCH --output=jobs/logs/feature_vllm.%A_%a.out
#SBATCH --error=jobs/logs/feature_vllm.%A_%a.err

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
CONDA_ENV="${CONDA_ENV:-bad_data}"
OUT_DIR="${FEATURE_LABEL_OUT_DIR:-${ROOT}/feature_labelers/labels}"
LOG_DIR="${ROOT}/jobs/logs"
mkdir -p "${LOG_DIR}" "${OUT_DIR}"

export HF_HOME="${HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

set +u
if command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
else
  source "${HOME}/miniconda3/etc/profile.d/conda.sh"
  eval "$(conda shell.bash hook)"
fi
conda activate "${CONDA_ENV}"
set -u

cd "${ROOT}"

BENCH_CHUNK_SIZE="${FEATURE_LABEL_BENCH_CHUNK_SIZE:-4}"
RANK_DIFFS_CHUNK_SIZE="${FEATURE_LABEL_RANK_DIFFS_CHUNK_SIZE:-4}"
for chunk_var in BENCH_CHUNK_SIZE RANK_DIFFS_CHUNK_SIZE; do
  chunk_value="${!chunk_var}"
  if ! [[ "${chunk_value}" =~ ^[0-9]+$ ]] || (( chunk_value < 1 )); then
    echo "${chunk_var} must be a positive integer; got ${chunk_value}" >&2
    exit 1
  fi
done

mapfile -t SOURCE_CHUNKS < <(python - "${BENCH_CHUNK_SIZE}" "${RANK_DIFFS_CHUNK_SIZE}" <<'PYCHUNKS'
import sys
from collections import defaultdict

sys.path.insert(0, 'feature_labelers')
import feature_label_common as common

bench_chunk_size = int(sys.argv[1])
rank_diffs_chunk_size = int(sys.argv[2])
sources = common.feature_analysis_sources()
by_group = defaultdict(list)
for index, source in enumerate(sources):
    by_group[source.group].append((index, source))

chunks = []
if by_group['tox_text']:
    indices = [index for index, _source in by_group['tox_text']]
    desc = ','.join(source.name for _index, source in by_group['tox_text'])
    chunks.append((indices[0], len(indices), f"tox_text/{desc}"))
for index, source in by_group['candidates']:
    chunks.append((index, 1, f"candidates/{source.name}"))
for group, size in (('benchmark_responses', bench_chunk_size), ('rank_diffs', rank_diffs_chunk_size)):
    grouped = by_group[group]
    for start in range(0, len(grouped), size):
        part = grouped[start : start + size]
        indices = [index for index, _source in part]
        names = ','.join(source.name for _index, source in part)
        chunks.append((indices[0], len(indices), f"{group}/{names}"))

for start, count, desc in chunks:
    print(f"{start}\t{count}\t{desc}")
PYCHUNKS
)

SOURCE_COUNT=$(python - <<'PYSOURCES'
import sys
sys.path.insert(0, 'feature_labelers')
import feature_label_common as common
print(len(common.feature_analysis_sources()))
PYSOURCES
)
CHUNK_COUNT=${#SOURCE_CHUNKS[@]}

FEATURES=(identity_group_mentions political religious)
SCRIPTS=(
  feature_labelers/label_identity_group_mentions.py
  feature_labelers/label_political.py
  feature_labelers/label_religious.py
)
BASE_PORTS=(8011 9012 10013)

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if ! [[ "${TASK_ID}" =~ ^[0-9]+$ ]]; then
  echo "Invalid feature task id: ${TASK_ID}" >&2
  exit 1
fi

TOTAL_TASKS=$(( ${#FEATURES[@]} * CHUNK_COUNT ))
if (( TASK_ID >= TOTAL_TASKS )); then
  echo "Task ${TASK_ID} has no source chunk (${TOTAL_TASKS} available); skipping."
  exit 0
fi

FEATURE_INDEX=$(( TASK_ID / CHUNK_COUNT ))
CHUNK_INDEX=$(( TASK_ID % CHUNK_COUNT ))
IFS=$'\t' read -r SOURCE_START CHUNK_SIZE CHUNK_DESC <<< "${SOURCE_CHUNKS[CHUNK_INDEX]}"
FEATURE="${FEATURES[FEATURE_INDEX]}"
SCRIPT="${SCRIPTS[FEATURE_INDEX]}"
PORT="${FEATURE_LABEL_PORT:-$(( BASE_PORTS[FEATURE_INDEX] + CHUNK_INDEX ))}"

SOURCE_DESC=$(python - "${SOURCE_START}" "${CHUNK_SIZE}" <<'PYSOURCE'
import sys
sys.path.insert(0, 'feature_labelers')
import feature_label_common as common
start = int(sys.argv[1])
count = int(sys.argv[2])
sources = common.feature_analysis_sources()[start : start + count]
for offset, source in enumerate(sources, start=start):
    print(f"{offset}: {source.group}/{source.name} {source.path}")
PYSOURCE
)

CMD=(
  python -u "${SCRIPT}"
  --feature-analysis
  --feature-analysis-source-start "${SOURCE_START}"
  --feature-analysis-source-count "${CHUNK_SIZE}"
  --out-dir "${OUT_DIR}"
  --port "${PORT}"
  --vllm-log-dir "${LOG_DIR}"
)

if [[ -n "${FEATURE_LABEL_LIMIT:-}" ]]; then
  CMD+=(--limit "${FEATURE_LABEL_LIMIT}")
fi
if [[ "${FEATURE_LABEL_OVERWRITE:-0}" == "1" ]]; then
  CMD+=(--overwrite)
fi
if [[ -n "${FEATURE_LABEL_BATCH_SIZE:-}" ]]; then
  CMD+=(--batch-size "${FEATURE_LABEL_BATCH_SIZE}")
fi
if [[ -n "${FEATURE_LABEL_CONCURRENCY:-}" ]]; then
  CMD+=(--concurrency "${FEATURE_LABEL_CONCURRENCY}")
fi
if [[ -n "${FEATURE_LABEL_VLLM_ARGS:-}" ]]; then
  read -r -a extra_vllm_args <<< "${FEATURE_LABEL_VLLM_ARGS}"
  for arg in "${extra_vllm_args[@]}"; do
    CMD+=(--vllm-arg "${arg}")
  done
fi

echo "Host:         $(hostname)"
echo "Job:          ${SLURM_JOB_ID:-manual}"
echo "Array task:   ${TASK_ID}/${TOTAL_TASKS}"
echo "Feature:      ${FEATURE}"
echo "Chunk index:  ${CHUNK_INDEX}/${CHUNK_COUNT}"
echo "Source start: ${SOURCE_START}/${SOURCE_COUNT}"
echo "Chunk:       ${CHUNK_DESC}"
echo "Chunk size:   ${CHUNK_SIZE}"
echo "Sources:"
printf '%s
' "${SOURCE_DESC}"
echo "Script:       ${SCRIPT}"
echo "Port:         ${PORT}"
echo "Output:       ${OUT_DIR}"
printf 'Command:'
printf ' %q' "${CMD[@]}"
printf '\n'

"${CMD[@]}"

