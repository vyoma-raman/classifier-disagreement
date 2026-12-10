#!/usr/bin/env bash
#SBATCH --job-name=abl_div_pairs
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=ablations/logs/%x.%j.out
#SBATCH --error=ablations/logs/%x.%j.err

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p "${ROOT}/ablations/logs"
cd "${ROOT}"
set +u
source "${HOME}/miniconda3/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-bad_data}"
set -u
python ablations/divergent_candidates/build_pairs.py
