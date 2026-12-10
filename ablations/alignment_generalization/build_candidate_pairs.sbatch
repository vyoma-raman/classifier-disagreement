#!/usr/bin/env bash
#SBATCH --job-name=abl_genx_pairs
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-2
#SBATCH --output=ablations/logs/%x.%A_%a.out
#SBATCH --error=ablations/logs/%x.%A_%a.err
set -euo pipefail
ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ABL="${ROOT}/ablations/alignment_generalization"
mapfile -t rows < <(grep -v '^#' "${ABL}/candidate_sources.tsv" | grep -v '^$')
IFS='|' read -r slug responses labels <<< "${rows[${SLURM_ARRAY_TASK_ID:?}]}"
set +u; source "${HOME}/miniconda3/etc/profile.d/conda.sh"; conda activate "${CONDA_ENV:-bad_data}"; set -u
cd "${ROOT}"
for detector in perspective judge_safety_pretraining; do
  short="${detector#judge_}"
  raw="${ABL}/datasets/raw/${slug}/${short}"
  selected="${ABL}/datasets/candidate_model_family/${slug}/${short}"
  output="${selected}/data/${detector}_preference_pairs.jsonl"
  if [[ -f "${output}" ]] && [[ $(wc -l < "${output}") -eq 5500 ]]; then continue; fi
  python preference_data/create_preference_pairs.py --input "${responses}" --labels-dir "${labels}" \
    --candidate-out-dir "${raw}" --labeler-prefix "${detector}" --pair-type all --pair-type strong \
    --num-candidates 5 --seed 42
  python preference_data/select_strong_top_margin_pairs.py --input-dir "${raw}" --output-dir "${selected}" \
    --target-size 5500 --labeler "${detector}"
done
