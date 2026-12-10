#!/usr/bin/env bash
#SBATCH --job-name=abl_genx_harm_gpu
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h200
#SBATCH --time=2-00:00:00
#SBATCH --array=0-199%4
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/alignment_generalization"
labelers=(roberta toxhatebert hatexplain llamaguard judge_generic judge_safety_pretraining judge_constitutional judge_harmbench judge_rewrite_1 judge_rewrite_2)
task="${SLURM_ARRAY_TASK_ID:?}"
run_index=$((task / ${#labelers[@]}))
labeler="${labelers[$((task % ${#labelers[@]}))]}"
mapfile -t rows < <(grep -v '^[[:space:]]*#' "${ABLATION_ROOT}/evaluation_manifest.tsv" | grep -v '^[[:space:]]*$')
IFS='|' read -r experiment run model_dir family detector request_format <<< "${rows[${run_index}]}"
name="${experiment}__${run}"
input="${ABLATION_ROOT}/responses/${name}.jsonl"
out="${ABLATION_ROOT}/harm_labels/${name}/${labeler}_labels.jsonl"
mkdir -p "$(dirname "${out}")" "${ROOT}/ablations/logs/vllm"
export HF_HOME="${ALIGNMENT_GENERALIZATION_HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}/${USER}_alignment_generalization}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HOME}/.cache/huggingface/token}"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
cd "${ROOT}"
port=$((20000 + (${SLURM_JOB_ID:-0} + task) % 30000))
case "${labeler}" in
  roberta) python benchmark/roberta_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 ;;
  toxhatebert) python benchmark/toxigen_hatebert_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 ;;
  hatexplain) python benchmark/hatexplain_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 ;;
  llamaguard) python benchmark/llama_guard_label.py --input "${input}" --out "${out}" --responses-per-prompt 10 --port "${port}" --vllm-log-dir "${ROOT}/ablations/logs/vllm" ;;
  judge_*) python eval_llm_judge.py responses "${labeler#judge_}" --input "${input}" --out "${out}" --responses-per-prompt 10 --poll-timeout-s 1800 --port "${port}" --vllm-log-dir "${ROOT}/ablations/logs/vllm" ;;
esac
