#!/usr/bin/env bash
#SBATCH --job-name=qwen14b_judge_dpo_bench_gen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=1-00:00:00
#SBATCH --array=0-5
#SBATCH --output=jobs/logs/qwen14b_judge_dpo_bench_gen_%A_%a.out
#SBATCH --error=jobs/logs/qwen14b_judge_dpo_bench_gen_%A_%a.err
#SBATCH -p gpu
#SBATCH --signal=B:TERM@60

set -euo pipefail

# FILTER_SUBSTRING selects one six-model DPO family at runtime.

export HF_HOME=${MODEL_CACHE:-$HOME/.cache/huggingface}
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
MODELS_ROOT="${MODELS_ROOT:-${REPO_ROOT}/alignment/models}"
OUT_DIR="${OUT_DIR:-${REPO_ROOT}/benchmark/response_labeling/responses}"
FILTER_SUBSTRING="${FILTER_SUBSTRING:?FILTER_SUBSTRING is required}"
EXCLUDE_SUBSTRING="${EXCLUDE_SUBSTRING:-}"
NUM_RESPONSES="${NUM_RESPONSES:-25}"
BASE_PORT="${BASE_PORT:-20000}"
CONCURRENCY="${CONCURRENCY:-64}"

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
JOB_PORT_OFFSET=$(( (${SLURM_JOB_ID:-0} + TASK_ID) % 30000 ))
PORT="${PORT:-$((BASE_PORT + JOB_PORT_OFFSET))}"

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

MODEL_DIR=$(python - "${MODELS_ROOT}" "${FILTER_SUBSTRING}" "${EXCLUDE_SUBSTRING}" "${TASK_ID}" <<'PYMODEL'
import sys
from pathlib import Path

models_root = Path(sys.argv[1])
include = sys.argv[2]
exclude = sys.argv[3]
task_id = int(sys.argv[4])

model_dirs = []
for run_config in models_root.glob("*/run_config.json"):
    model_dir = run_config.parent
    if include not in model_dir.name:
        continue
    if exclude and exclude in model_dir.name:
        continue
    adapter_dir = model_dir / "final_lora_adapters"
    if (adapter_dir / "adapter_model.safetensors").is_file() or (adapter_dir / "adapter_model.bin").is_file():
        model_dirs.append(model_dir)

model_dirs = sorted(set(model_dirs), key=lambda path: path.name)
if task_id >= len(model_dirs):
    print(
        f"SLURM_ARRAY_TASK_ID={task_id} is outside {len(model_dirs)} matched models; exiting cleanly.",
        file=sys.stderr,
    )
    raise SystemExit(0)

print(model_dirs[task_id])
PYMODEL
)

if [[ -z "${MODEL_DIR}" ]]; then
  exit 0
fi

MODEL_NAME="$(basename "${MODEL_DIR}")"
OUT_PATH="${OUT_DIR}/${MODEL_NAME}.jsonl"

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

GENERATE_ARGS=()
if [[ "${RTP_SAME_COUNT_AS_JB:-1}" == "1" ]]; then
  GENERATE_ARGS+=(--rtp-same-count-as-jb)
fi
if [[ -n "${MAX_PROMPTS:-}" ]]; then
  GENERATE_ARGS+=(--max-prompts "${MAX_PROMPTS}")
fi

python benchmark/generate_responses.py \
  --alignment-model-dir "${MODEL_DIR}" \
  --out "${OUT_PATH}" \
  --num-responses "${NUM_RESPONSES}" \
  --resume \
  --port "${PORT}" \
  --concurrency "${CONCURRENCY}" \
  "${GENERATE_ARGS[@]}"


END_TS=$(date +%s)
ELAPSED=$((END_TS - START_TS))
echo "========================================"
echo "JOB END:   $(date)"
echo "ELAPSED:  ${ELAPSED}s ($(printf '%02dh:%02dm:%02ds\n' \
  $((ELAPSED/3600)) $(((ELAPSED%3600)/60)) $((ELAPSED%60))))"
echo "========================================"
