#!/bin/bash
#SBATCH --job-name=olmo_mmlu_lite
#SBATCH --partition=gpu
#SBATCH --constraint="a100|h200"
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --array=0-15%4
#SBATCH --requeue
#SBATCH --output=jobs/logs/olmo_mmlu_lite_%A_%a.out
#SBATCH --error=jobs/logs/olmo_mmlu_lite_%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source $HOME/miniconda3/etc/profile.d/conda.sh
conda activate bad_data
set -u

MANIFEST=benchmark/generation_quality/mmlu/olmo_models.tsv
OUT_DIR=benchmark/generation_quality/mmlu/olmo_results
mapfile -t MODELS < <(grep -v '^#' "$MANIFEST")
IFS='|' read -r SLUG DISPLAY MODEL ADAPTER ITI <<< "${MODELS[$SLURM_ARRAY_TASK_ID]}"

ARGS=(
  --model "$MODEL"
  --model-name "$SLUG"
  --out "$OUT_DIR/$SLUG.jsonl"
  --metrics-out "$OUT_DIR/$SLUG.metrics.json"
  --batch-size 16
  --torch-dtype bfloat16
  --perplexity-scope answer
  --trust-remote-code
)
[[ -n "$ADAPTER" ]] && ARGS+=(--adapter "$ADAPTER")
[[ -n "$ITI" ]] && ARGS+=(--iti-artifacts "$ITI" --iti-strength 3)
[[ -f "$OUT_DIR/$SLUG.metrics.json" ]] || python benchmark/generation_quality/mmlu/mmlu.py "${ARGS[@]}"

python benchmark/generation_quality/mmlu/collect_table.py \
  --manifest "$MANIFEST" \
  --metrics-dir "$OUT_DIR" \
  --out "$OUT_DIR/olmo_mmlu_lite_booktabs.tex" \
  --allow-incomplete
