#!/usr/bin/env bash
#SBATCH --job-name=abl_det_gpt5n
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-2
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err
#SBATCH --requeue

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
prompts=(generic safety_pretraining constitutional)
prompt="${prompts[${SLURM_ARRAY_TASK_ID:?}]}"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
cd "${ROOT}"
python ablations/detector_family/label_gpt5nano_batch.py "${prompt}"
