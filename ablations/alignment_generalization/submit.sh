#!/usr/bin/env bash
set -euo pipefail
cd "${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
mkdir -p ablations/logs
pairs=$(sbatch --parsable ablations/alignment_generalization/build_candidate_pairs.sbatch)
train=$(sbatch --parsable --dependency="afterok:${pairs}" ablations/alignment_generalization/train_models.sbatch)
new_gen=$(sbatch --parsable --array=0-11%6 --dependency="afterok:${train}" ablations/alignment_generalization/generate_responses.sbatch)
natural_gen=$(sbatch --parsable --array=12-19%6 ablations/alignment_generalization/generate_responses.sbatch)
generation="afterok:${new_gen}:${natural_gen}"
harm_gpu=$(sbatch --parsable --dependency="${generation}" ablations/alignment_generalization/label_harm_gpu.sbatch)
features=$(sbatch --parsable --dependency="${generation}" ablations/alignment_generalization/label_features.sbatch)
api_dependency="${generation}"
if [[ -n "${API_AFTER_JOB_ID:-}" ]]; then api_dependency+=",afterany:${API_AFTER_JOB_ID}"; fi
harm_api=$(sbatch --parsable --dependency="${api_dependency}" ablations/alignment_generalization/label_harm_api.sbatch)
tables=$(sbatch --parsable --job-name=abl_genx_tables --dependency="afterok:${harm_gpu}:${harm_api}" ablations/alignment_generalization/plot_results.sbatch --harm-tables-only)
plot=$(sbatch --parsable --dependency="afterok:${harm_gpu}:${features}:${harm_api}" ablations/alignment_generalization/plot_results.sbatch)
printf '%-24s %s\n' pairs "$pairs" train "$train" new_generation "$new_gen" naturalistic_generation "$natural_gen" harm_gpu "$harm_gpu" features "$features" harm_api "$harm_api" tables "$tables" plot "$plot"
