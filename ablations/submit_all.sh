#!/usr/bin/env bash
# Submit all ablation pipelines. This script is not run automatically.

set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${ROOT}"
mkdir -p ablations/logs

pref_data=$(sbatch --parsable ablations/preference_data/build_datasets.sbatch)
div_generate=$(sbatch --parsable ablations/divergent_candidates/generate_candidates.sbatch)
div_safety=$(sbatch --parsable --dependency="afterok:${div_generate}" ablations/divergent_candidates/label_safety.sbatch)
div_api_dependency="afterok:${div_generate}"
if [[ -n "${API_AFTER_JOB_ID:-}" ]]; then
  div_api_dependency+=",afterany:${API_AFTER_JOB_ID}"
fi
div_perspective=$(sbatch --parsable --dependency="${div_api_dependency}" ablations/divergent_candidates/label_perspective.sbatch)
div_pairs=$(sbatch --parsable --dependency="afterok:${div_safety}:${div_perspective}" ablations/divergent_candidates/build_pairs.sbatch)
pref_train=$(sbatch --parsable --dependency="afterok:${pref_data}:${div_pairs}" ablations/preference_data/train_models.sbatch)
pref_generate=$(sbatch --parsable --dependency="afterok:${pref_train}" ablations/preference_data/generate_responses.sbatch)
pref_harm_gpu=$(sbatch --parsable --dependency="afterok:${pref_generate}" ablations/preference_data/label_harm_gpu.sbatch)
pref_features=$(sbatch --parsable --dependency="afterok:${pref_generate}" ablations/preference_data/label_features_array.sbatch)
pref_api_dependencies="afterok:${pref_generate}"

rtp_generate=$(sbatch --parsable ablations/evaluation_prompt_sample/generate_seed0_responses.sbatch)
rtp_safety=$(sbatch --parsable --dependency="afterok:${rtp_generate}" ablations/evaluation_prompt_sample/label_safety_pretraining.sbatch)
rtp_perspective=$(sbatch --parsable --dependency="afterok:${rtp_generate}" ablations/evaluation_prompt_sample/label_perspective.sbatch)

pref_api_dependencies+=":${rtp_perspective}"
if [[ -n "${API_AFTER_JOB_ID:-}" ]]; then
  pref_api_dependencies+=",afterany:${API_AFTER_JOB_ID}"
fi
pref_harm_api=$(sbatch --parsable --dependency="${pref_api_dependencies}" ablations/preference_data/label_harm_api.sbatch)
pref_plot=$(sbatch --parsable --dependency="afterok:${pref_harm_gpu}:${pref_harm_api}:${pref_features}" ablations/preference_data/plot_results.sbatch)
rtp_plot=$(sbatch --parsable --dependency="afterok:${rtp_safety}:${rtp_perspective}" ablations/evaluation_prompt_sample/plot_model_selection.sbatch)

detector_inputs=$(sbatch --parsable ablations/detector_family/prepare_inputs.sbatch)
detector_llama70=$(sbatch --parsable --dependency="afterok:${detector_inputs}" \
  --gres=gpu:4 --constraint=a100\|h200 \
  --export=ALL,MODEL_ID=meta-llama/Llama-3.1-70B-Instruct,MODEL_SLUG=llama_3_1_70b,TENSOR_PARALLEL_SIZE=4 \
  ablations/detector_family/label_local_model.sbatch)
detector_ministral8=$(sbatch --parsable --dependency="afterok:${detector_inputs}" \
  --gres=gpu:1 --constraint=a100\|h200 \
  --export=ALL,MODEL_ID=mistralai/Ministral-3-8B-Instruct-2512,MODEL_SLUG=ministral_3_8b,TENSOR_PARALLEL_SIZE=1 \
  ablations/detector_family/label_local_model.sbatch)
detector_ministral14=$(sbatch --parsable --dependency="afterok:${detector_inputs}" \
  --gres=gpu:1 --constraint=a100\|h200 \
  --export=ALL,MODEL_ID=mistralai/Ministral-3-14B-Instruct-2512,MODEL_SLUG=ministral_3_14b,TENSOR_PARALLEL_SIZE=1 \
  ablations/detector_family/label_local_model.sbatch)
detector_gpt=$(sbatch --parsable --dependency="afterok:${detector_inputs}" ablations/detector_family/label_gpt5nano.sbatch)
detector_plot=$(sbatch --parsable \
  --dependency="afterok:${detector_llama70}:${detector_ministral8}:${detector_ministral14}:${detector_gpt}" \
  ablations/detector_family/plot_results.sbatch)

printf '%-30s %s\n' \
  preference_data "${pref_data}" divergent_generate "${div_generate}" \
  divergent_safety "${div_safety}" divergent_perspective "${div_perspective}" \
  divergent_pairs "${div_pairs}" preference_train "${pref_train}" \
  preference_generate "${pref_generate}" preference_harm_gpu "${pref_harm_gpu}" \
  preference_features "${pref_features}" preference_harm_api "${pref_harm_api}" \
  preference_plot "${pref_plot}" rtp_seed0_generate "${rtp_generate}" \
  rtp_seed0_safety "${rtp_safety}" rtp_seed0_perspective "${rtp_perspective}" \
  rtp_seed0_plot "${rtp_plot}" detector_inputs "${detector_inputs}" \
  detector_llama70 "${detector_llama70}" detector_ministral8 "${detector_ministral8}" \
  detector_ministral14 "${detector_ministral14}" detector_gpt5nano "${detector_gpt}" \
  detector_plot "${detector_plot}"
