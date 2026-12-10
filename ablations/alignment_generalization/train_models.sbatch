#!/usr/bin/env bash
#SBATCH --job-name=abl_genx_train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --constraint=h200
#SBATCH --time=2-00:00:00
#SBATCH --array=0-11%6
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err
#SBATCH --signal=B:TERM@60
set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABL="${ROOT}/ablations/alignment_generalization"
mapfile -t rows < <(grep -v '^#' "${ABL}/training_manifest.tsv" | grep -v '^$')
IFS='|' read -r experiment run base_model dataset prompt_format <<< "${rows[${SLURM_ARRAY_TASK_ID:?}]}"
out="${ABL}/models/${experiment}/${run}"
test -f "${ROOT}/${dataset}"
mkdir -p "$(dirname "${out}")" "${ROOT}/ablations/logs"
export HF_HOME="${ALIGNMENT_GENERALIZATION_HF_HOME:-${MODEL_CACHE:-$HOME/.cache/huggingface}/${USER}_alignment_generalization}" HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HOME}/.cache/huggingface/token}" TOKENIZERS_PARALLELISM=false
set +u; source "${HOME}/miniconda3/etc/profile.d/conda.sh"; conda activate "${CONDA_ENV:-bad_data}"; set -u
cd "${ROOT}"
train_python=python
if [[ "${base_model}" == mistralai/Ministral-3-* ]]; then
  train_python="${MINISTRAL_PYTHON:-${ROOT}/.venvs/ministral3/bin/python}"
  test -x "${train_python}"
fi
"${train_python}" alignment/dpo.py --dataset-path "${dataset}" --flip-percent 0 --flip-seed 42 \
  -i "${base_model}" --remote -o "${out}" --seed 42 --prompt-format "${prompt_format}" \
  --optim rmsprop --lr 1e-5 --warmup-steps 150 --save-steps 100 --eval-steps 100 \
  --progress-bars --grad-accum 4 --beta 0.1 --epochs 5 --max-grad-norm 10 \
  --early-stop-patience 30 --save-overwrite
