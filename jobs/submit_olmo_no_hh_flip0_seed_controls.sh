#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/preference_data/pairs/qwen_14b/archived/candidates_5_balanced_valid_seed42/data}"
cd "${REPO_ROOT}"

MODEL_SPECS=(
  perspective
  openai_moderation
  roberta
  toxigen_hatebert
  hatexplain
  llama_guard
  judge_constitutional
  judge_generic
  judge_harmbench
  judge_rewrite_1
  judge_rewrite_2
  judge_safety_pretraining
)

TRAIN_SEED="${TRAIN_SEED:-0}"
BENCH_JOBS=()

for LABELER_GROUP in "${MODEL_SPECS[@]}"; do
  MODEL_NAME="olmo_7b_${LABELER_GROUP}_strong_5candidates_balanced_no_hh_rlhf_flip0pct_seed${TRAIN_SEED}"
  MODEL_DIR="${REPO_ROOT}/alignment/models/${MODEL_NAME}"
  RESPONSE_PATH="${REPO_ROOT}/benchmark/response_labeling/responses/${MODEL_NAME}.jsonl"

  if [[ -f "${RESPONSE_PATH}" ]]; then
    printf '%s\n  response already exists; skipping training and generation\n' "${MODEL_NAME}"
    continue
  fi

  TRAIN_DEPENDENCY=()
  if [[ -f "${MODEL_DIR}/final_lora_adapters/adapter_model.safetensors" || -f "${MODEL_DIR}/final_lora_adapters/adapter_model.bin" ]]; then
    printf '%s\n  model already exists; skipping training\n' "${MODEL_NAME}"
  else
    TRAIN_JOB=$(sbatch --parsable \
      --array=10 \
      --job-name="train_${MODEL_NAME}" \
      --export="ALL,DATA_DIR=${DATA_DIR},LABELER_GROUP=${LABELER_GROUP},TRAIN_SEED=${TRAIN_SEED}" \
      jobs/dpo_olmo_7b_5cand_strong_flips_no_hh.sbatch)
    TRAIN_DEPENDENCY=(--dependency="afterok:${TRAIN_JOB}")
  fi

  BENCH_JOB=$(sbatch --parsable \
    --array=0 \
    "${TRAIN_DEPENDENCY[@]}" \
    --job-name="bench_${MODEL_NAME}" \
    --export="ALL,MODEL_NAME_OVERRIDE=${MODEL_NAME}" \
    jobs/generate_olmo_nonrewrite_seed_control_responses.sbatch)
  BENCH_JOBS+=("${BENCH_JOB}")

  printf '%s\n  benchmark: %s_0\n' "${MODEL_NAME}" "${BENCH_JOB}"
done

if (( ${#BENCH_JOBS[@]} )); then
  FEATURE_DEPENDENCY=$(IFS=:; echo "${BENCH_JOBS[*]}")
  for FEATURE in identity_group_mentions political religious lexical_hate sentiment sexual violence; do
    FEATURE_JOB=$(sbatch --parsable \
      --dependency="afterok:${FEATURE_DEPENDENCY}" \
      --job-name="feature_${FEATURE}_olmo_seed0" \
      jobs/label_feature.sbatch "${FEATURE}" models)
    printf 'feature %-24s %s (afterok:%s)\n' "${FEATURE}" "${FEATURE_JOB}" "${FEATURE_DEPENDENCY}"
  done
fi
