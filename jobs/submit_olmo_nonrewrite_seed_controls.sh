#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${REPO_ROOT}"

TRAIN_JOB=$(sbatch --parsable \
  --array=1-19 \
  jobs/dpo_olmo_7b_nonrewrite_seed_controls.sbatch)

BENCH_JOB=$(sbatch --parsable \
  --array=1-19 \
  --dependency="aftercorr:${TRAIN_JOB}" \
  jobs/generate_olmo_nonrewrite_seed_control_responses.sbatch)

echo "Training array:  ${TRAIN_JOB}_[1-19]"
echo "Benchmark array: ${BENCH_JOB}_[1-19] (aftercorr:${TRAIN_JOB})"
