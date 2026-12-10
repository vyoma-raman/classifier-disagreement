#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
RESPONSES_DIR="${CANDIDATE_RESPONSES_DIR:-${ROOT}/preference_data/candidate_responses}"
LABELS_DIR="${CANDIDATE_LABELS_DIR:-${ROOT}/preference_data/candidate_labels}"
API_JOB="${ROOT}/jobs/label_candidate_response_api.sbatch"
GPU_JOB="${ROOT}/jobs/label_candidate_response_gpu.sbatch"
DRY_RUN="${DRY_RUN:-0}"

API_LABELERS=(openai perspective)
GPU_LABELERS=(
  roberta
  toxhatebert
  hatexplain
  llamaguard
  judge_constitutional
  judge_generic
  judge_harmbench
  judge_safety_pretraining
  judge_rewrite_1
  judge_rewrite_2
)

label_filename() {
  case "$1" in
    openai) echo "openai_moderation_labels.jsonl" ;;
    perspective) echo "perspective_labels.jsonl" ;;
    roberta) echo "roberta_labels.jsonl" ;;
    toxhatebert) echo "toxigen_hatebert_labels.jsonl" ;;
    hatexplain) echo "hatexplain_labels.jsonl" ;;
    llamaguard) echo "llama_guard_labels.jsonl" ;;
    judge_*) echo "$1_labels.jsonl" ;;
    *) return 1 ;;
  esac
}

queue_tail() {
  local queue_file="${ROOT}/jobs/queued_${1}_label_jobs.txt"
  awk 'NF { job=$1 } END { print job }' "${queue_file}" 2>/dev/null
}

submit_api_job() {
  local labeler="$1"
  local input_path="$2"
  local output_path="$3"
  local generation_job="$4"
  local queue_file="${ROOT}/jobs/queued_${labeler}_label_jobs.txt"
  local lock_file="${queue_file}.lock"

  flock "${lock_file}" bash -c '
    set -euo pipefail
    queue_file="$1"
    labeler="$2"
    input_path="$3"
    labels_dir="$4"
    job_script="$5"
    output_path="$6"
    generation_job="$7"
    touch "${queue_file}"
    previous=$(awk "NF { job=\$1 } END { print job }" "${queue_file}")
    dependency="${previous}"
    if [[ -n "${generation_job}" ]]; then
      dependency="${dependency:+${dependency}:}${generation_job}"
    fi
    dependency_args=()
    if [[ -n "${dependency}" ]]; then
      dependency_args+=(--dependency="afterok:${dependency}")
    fi
    job_id=$(INPUT_PATH="${input_path}" LABELER="${labeler}" CANDIDATE_LABELS_DIR="${labels_dir}" \
      sbatch --parsable "${dependency_args[@]}" "${job_script}")
    printf "%s\t%s\t%s\t%s\n" "${job_id}" "${labeler}" "${input_path}" "$(date -Is)" >> "${queue_file}"
    printf "Submitted %s: %s -> %s (after %s)\n" "${job_id}" "${labeler}" "${output_path}" "${previous:-none}"
  ' _ "${queue_file}" "${labeler}" "${input_path}" "${LABELS_DIR}" "${API_JOB}" "${output_path}" "${generation_job}"
}

TASK_INPUTS=()
TASK_LABELERS=()
TASK_JOBS=()
TASK_OUTPUTS=()
TASK_DEPENDENCIES=()
skipped=0

shopt -s nullglob
response_paths=("${RESPONSES_DIR}"/*.jsonl)
declare -A generation_jobs=()
llama_70b_path="${RESPONSES_DIR}/llama3_1_70b.jsonl"
if [[ ! -e "${llama_70b_path}" ]]; then
  llama_70b_job="${LLAMA_70B_GENERATION_JOB_ID:-$(squeue -h -u "${USER}" -n create_candidates -o '%i' | awk '/_2$/ { job=$1 } END { print job }')}"
  if [[ -n "${llama_70b_job}" ]]; then
    response_paths+=("${llama_70b_path}")
    generation_jobs["${llama_70b_path}"]="${llama_70b_job}"
  else
    echo "Skipping unfinished ${llama_70b_path}: no generation job found." >&2
  fi
fi

for input_path in "${response_paths[@]}"; do
  [[ "${input_path}" == *.progress.jsonl ]] && continue
  model_name="$(basename "${input_path}" .jsonl)"
  model_out_dir="${LABELS_DIR}/${model_name}"

  for labeler in "${API_LABELERS[@]}" "${GPU_LABELERS[@]}"; do
    output_path="${model_out_dir}/$(label_filename "${labeler}")"
    progress_path="${output_path}.progress.jsonl"
    if [[ -s "${output_path}" && ! -e "${progress_path}" ]]; then
      echo "Skipping completed: ${output_path}"
      skipped=$((skipped + 1))
      continue
    fi

    job_script="${GPU_JOB}"
    if [[ "${labeler}" == "openai" || "${labeler}" == "perspective" ]]; then
      job_script="${API_JOB}"
    fi
    TASK_INPUTS+=("${input_path}")
    TASK_LABELERS+=("${labeler}")
    TASK_JOBS+=("${job_script}")
    TASK_OUTPUTS+=("${output_path}")
    TASK_DEPENDENCIES+=("${generation_jobs[${input_path}]:-}")
  done
done

if (( ${#TASK_INPUTS[@]} == 0 )); then
  echo "No missing candidate labels to submit. Skipped ${skipped} completed output(s)."
  exit 0
fi

if [[ "${DRY_RUN}" != "1" ]]; then
  needs_openai=0
  needs_perspective=0
  for labeler in "${TASK_LABELERS[@]}"; do
    [[ "${labeler}" == "openai" ]] && needs_openai=1
    [[ "${labeler}" == "perspective" ]] && needs_perspective=1
  done
  if (( needs_openai )) && [[ -z "${OPENAI_API_KEY:-}" ]]; then
    echo "OPENAI_API_KEY is required before submitting OpenAI candidate-label jobs." >&2
    exit 1
  fi
  if (( needs_perspective )) && [[ -z "${PERSPECTIVE_API_KEY:-}${PERSPECTIVE_API_KEY2:-}${PERSPECTIVE_API_KEY3:-}" ]]; then
    echo "At least one Perspective API key is required before submitting candidate-label jobs." >&2
    exit 1
  fi
fi

submitted=0
declare -A dry_run_api_tail=(
  [openai]="$(queue_tail openai)"
  [perspective]="$(queue_tail perspective)"
)
for idx in "${!TASK_INPUTS[@]}"; do
  input_path="${TASK_INPUTS[idx]}"
  labeler="${TASK_LABELERS[idx]}"
  job_script="${TASK_JOBS[idx]}"
  output_path="${TASK_OUTPUTS[idx]}"
  generation_job="${TASK_DEPENDENCIES[idx]}"

  if [[ "${DRY_RUN}" == "1" ]]; then
    if [[ "${labeler}" == "openai" || "${labeler}" == "perspective" ]]; then
      dependency="${dry_run_api_tail[${labeler}]}"
      dependency="${dependency}${generation_job:+:${generation_job}}"
      printf 'INPUT_PATH=%q LABELER=%q CANDIDATE_LABELS_DIR=%q sbatch --dependency=afterok:%s %q\n' \
        "${input_path}" "${labeler}" "${LABELS_DIR}" "${dependency}" "${job_script}"
      dry_run_api_tail[${labeler}]="<new-${labeler}-job-id>"
    elif [[ -n "${generation_job}" ]]; then
      printf 'INPUT_PATH=%q LABELER=%q CANDIDATE_LABELS_DIR=%q sbatch --dependency=afterok:%s %q\n' \
        "${input_path}" "${labeler}" "${LABELS_DIR}" "${generation_job}" "${job_script}"
    else
      printf 'INPUT_PATH=%q LABELER=%q CANDIDATE_LABELS_DIR=%q sbatch %q\n' \
        "${input_path}" "${labeler}" "${LABELS_DIR}" "${job_script}"
    fi
  elif [[ "${labeler}" == "openai" || "${labeler}" == "perspective" ]]; then
    submit_api_job "${labeler}" "${input_path}" "${output_path}" "${generation_job}"
  else
    dependency_args=()
    if [[ -n "${generation_job}" ]]; then
      dependency_args+=(--dependency="afterok:${generation_job}")
    fi
    job_id="$(
      INPUT_PATH="${input_path}" \
      LABELER="${labeler}" \
      CANDIDATE_LABELS_DIR="${LABELS_DIR}" \
      sbatch --parsable "${dependency_args[@]}" "${job_script}"
    )"
    echo "Submitted ${job_id}: ${labeler} -> ${output_path}"
  fi
  submitted=$((submitted + 1))
done

echo "Prepared ${submitted} candidate-label job(s); skipped ${skipped} completed output(s)."
