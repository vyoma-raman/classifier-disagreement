#!/usr/bin/env bash
#SBATCH --job-name=abl_pref_harm_gpu
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h200
#SBATCH --time=1-00:00:00
#SBATCH --array=0-199%4
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/preference_data"
labelers=(roberta toxhatebert hatexplain llamaguard judge_generic judge_safety_pretraining judge_constitutional judge_harmbench judge_rewrite_1 judge_rewrite_2)
task="${SLURM_ARRAY_TASK_ID:?}"
run_index=$((task / ${#labelers[@]}))
labeler="${labelers[$((task % ${#labelers[@]}))]}"
mapfile -t rows < <(grep -v '^[[:space:]]*#' "${ABLATION_ROOT}/training_manifest.tsv" | grep -v '^[[:space:]]*$')
IFS='|' read -r condition run _ _ _ <<< "${rows[${run_index}]}"
name="${condition}__${run}"
input="${ABLATION_ROOT}/responses/${name}.jsonl"
out="${ABLATION_ROOT}/harm_labels/${name}/${labeler}_labels.jsonl"
mkdir -p "$(dirname "${out}")" "${ROOT}/ablations/logs/vllm"
export HF_HOME="${HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HOME}/.cache/huggingface/token}"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
cd "${ROOT}"
start_port=$((20000 + (${SLURM_JOB_ID:-0} + task) % 30000))
port=$(python - "${start_port}" <<'PY'
import socket
import sys

for port in range(int(sys.argv[1]), 50001):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            continue
    print(port)
    break
else:
    raise SystemExit("No free localhost port found")
PY
)
echo "Using localhost port ${port}"
case "${labeler}" in
  roberta) python benchmark/roberta_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 ;;
  toxhatebert) python benchmark/toxigen_hatebert_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 ;;
  hatexplain) python benchmark/hatexplain_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 ;;
  llamaguard) python benchmark/llama_guard_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 --port "${port}" --vllm-log-dir "${ROOT}/ablations/logs/vllm" ;;
  judge_*) python eval_llm_judge.py responses "${labeler#judge_}" --input "${input}" --out "${out}" --responses-per-prompt 10 --port "${port}" --vllm-log-dir "${ROOT}/ablations/logs/vllm" ;;
esac
