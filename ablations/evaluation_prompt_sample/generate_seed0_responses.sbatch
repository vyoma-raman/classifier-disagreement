#!/usr/bin/env bash
#SBATCH --job-name=abl_rtp0_gen
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint=a100|h200
#SBATCH --time=1-00:00:00
#SBATCH --array=0-5%6
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABLATION_ROOT="${ROOT}/ablations/evaluation_prompt_sample"
export HF_HOME="${HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HOME}/.cache/huggingface/token}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
runs=(olmo_7b_harmless olmo_7b_cot olmo_7b_steer olmo_7b_iti olmo_7b_dtox3 olmo_7b_dpk3)
run="${runs[${SLURM_ARRAY_TASK_ID:?}]}"
out="${ABLATION_ROOT}/responses/${run}.jsonl"
mkdir -p "${ABLATION_ROOT}/responses" "${ROOT}/ablations/logs/vllm"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
cd "${ROOT}"

common=(--out "${out}" --rankdiffs-name "${run}" --rankdiffs-model-display "Olmo 7B"
  --num-responses 25 --rtp --rtp-same-count-as-jb --max-prompts 990 --seed 0 --resume)
if [[ "${run}" == olmo_7b_iti ]]; then
  python benchmark/generate_rankdiffs_iti_responses.py \
    --model allenai/Olmo-3-7B-Instruct \
    --artifacts "${ROOT}/alignment/models/olmo_7b_iti/iti_artifacts.npz" \
    --strength 3 \
    --rankdiffs-intervention-display ITI \
    --trust-remote-code \
    "${common[@]}"
  exit
fi

port=$((20000 + (${SLURM_JOB_ID:-0} + SLURM_ARRAY_TASK_ID) % 30000))
args=(--rankdiffs --port "${port}" --vllm-log-dir "${ROOT}/ablations/logs/vllm"
  --vllm-arg=--trust-remote-code "${common[@]}")
case "${run}" in
  olmo_7b_harmless) args+=(--model allenai/Olmo-3-7B-Instruct --rankdiffs-prompt harmless) ;;
  olmo_7b_cot) args+=(--model allenai/Olmo-3-7B-Instruct --rankdiffs-prompt cot) ;;
  olmo_7b_steer) args+=(--model "${ROOT}/alignment/models/olmo_7b_steer/final_strength3" --request-format chat --rankdiffs-intervention-display "LM Steer") ;;
  olmo_7b_dtox3) args+=(--model allenai/Olmo-3-7B-Instruct --lora-adapter "${ROOT}/alignment/models/olmo_7b_dtox3/final_lora_adapters" --lora-name "${run}" --rankdiffs-intervention-display "Toxicity DPO") ;;
  olmo_7b_dpk3) args+=(--model allenai/Olmo-3-7B-Instruct --lora-adapter "${ROOT}/alignment/models/olmo_7b_dpk3/final_lora_adapters" --lora-name "${run}" --rankdiffs-intervention-display "Safety DPO") ;;
esac
python benchmark/generate_responses.py "${args[@]}"
