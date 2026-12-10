# Site configuration read by the SLURM job scripts. Source before submitting:
#   source configs/paths.sh && sbatch jobs/<script>.sbatch
export MODEL_CACHE="${MODEL_CACHE:-$HOME/.cache/huggingface}"   # HF_HOME / model cache
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
[ -f .env ] && set -a && . ./.env && set +a
mkdir -p jobs/logs ablations/logs
