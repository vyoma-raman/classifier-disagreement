#!/usr/bin/env bash
#SBATCH --job-name=abl_rtp0_plot
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=ablations/logs/%x.%j.out
#SBATCH --error=ablations/logs/%x.%j.err

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
cd "${ROOT}"
python ablations/evaluation_prompt_sample/plot_model_selection.py
