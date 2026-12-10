#!/usr/bin/env bash
# Submit only the prompt-variant candidate ablation. Nothing runs automatically.
set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${ROOT}"
mkdir -p ablations/logs

generate=$(sbatch --parsable ablations/divergent_candidates/generate_candidates.sbatch)
safety=$(sbatch --parsable --dependency="afterok:${generate}" ablations/divergent_candidates/label_safety.sbatch)
perspective_dependency="afterok:${generate}"
if [[ -n "${API_AFTER_JOB_ID:-}" ]]; then
  perspective_dependency+=",afterany:${API_AFTER_JOB_ID}"
fi
perspective=$(sbatch --parsable --dependency="${perspective_dependency}" ablations/divergent_candidates/label_perspective.sbatch)
pairs=$(sbatch --parsable --dependency="afterok:${safety}:${perspective}" ablations/divergent_candidates/build_pairs.sbatch)
train=$(sbatch --parsable --dependency="afterok:${pairs}" --array=16-19%4 ablations/preference_data/train_models.sbatch)
responses=$(sbatch --parsable --dependency="afterok:${train}" --array=16-19%4 ablations/preference_data/generate_responses.sbatch)
harm_gpu=$(sbatch --parsable --dependency="afterok:${responses}" --array=160-199%4 ablations/preference_data/label_harm_gpu.sbatch)
features=$(sbatch --parsable --dependency="afterok:${responses}" --array=96-119%6 ablations/preference_data/label_features_array.sbatch)
harm_api_dependency="afterok:${responses}"
if [[ -n "${API_AFTER_JOB_ID:-}" ]]; then
  harm_api_dependency+=",afterany:${API_AFTER_JOB_ID}"
fi
harm_api=$(sbatch --parsable --dependency="${harm_api_dependency}" --array=32-39%1 ablations/preference_data/label_harm_api.sbatch)
plot=$(sbatch --parsable --dependency="afterok:${harm_gpu}:${features}:${harm_api}" ablations/preference_data/plot_results.sbatch)

printf "%-24s %s\n" \
  generate "${generate}" safety "${safety}" perspective "${perspective}" pairs "${pairs}" \
  train "${train}" responses "${responses}" harm_gpu "${harm_gpu}" features "${features}" \
  harm_api "${harm_api}" plot "${plot}"
