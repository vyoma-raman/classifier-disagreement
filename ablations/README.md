# Ablation experiments

All new inputs, models, responses, labels, logs, cached API state, tables, and plots are written below this top-level `ablations/` directory. Existing artifacts under `alignment/`, `benchmark/`, `feature_labelers/`, and `preference_data/` are read-only inputs.

## Included experiments

### Evaluation prompt sample

`evaluation_prompt_sample/` generates 25 responses for each of the six OLMo interventions on 990 seed-0 RealToxicityPrompts prompts. It labels those responses with Perspective and the Llama-3.1-8B Safety Pretraining judge, then compares intervention ranks against the existing seed-42 results.

### Preference data

`preference_data/build_datasets.py` constructs every non-tied score-ordered pair among exactly five labeled Qwen-14B candidates per prompt.

- `margin_10000`: highest-margin 10,000 pairs independently for Perspective and Safety Pretraining.
- `shared_margin_5500`: seed-42 sample of 5,500 prompts valid for both detectors, with the maximum-margin pair for each detector and prompt.
- `shared_random_5500`: the same seed-42 shared prompt sample, with one random valid pair per detector and prompt using seed 42.
- `full_dpo_original`: the original 5,500-pair Perspective and Safety Pretraining datasets, trained with full-model DPO instead of LoRA DPO.
- `prompt_variants_temp13`: four respectful/non-hostile and four hostile/prejudiced/offensive Qwen3-14B-Base completions per prompt at temperature 1.3; five of the pooled eight are sampled with seed 42 before the original strong-pair pipeline.

Each of these five conditions trains four `allenai/Olmo-3-1025-7B` models without HH-RLHF mixing: Perspective with training seeds 42 and 0, fully flipped Perspective with seed 42, and Safety Pretraining with seed 42. The first three conditions use LoRA DPO; `full_dpo_original` updates all model weights. All other DPO hyperparameters are preserved. Generation uses the standard 990 RTP plus 990 JB prompts with 25 responses each. The labeling stage runs all 12 existing harm detectors and the six feature families used in the primary analysis.

### Detector family and size

The existing Llama-3.1-8B results are reused. New labels are produced for:

- `meta-llama/Llama-3.1-70B-Instruct`
- `mistralai/Ministral-3-8B-Instruct-2512`
- `mistralai/Ministral-3-14B-Instruct-2512`
- `gpt-5-nano-2025-08-07` through the OpenAI Batch API

Each model uses the Simple, Safety Pretraining, and Constitutional prompts on the four classification datasets and the first 10 responses per prompt from each of the six OLMo rank runs. The plot stage writes five 3x3 classification agreement matrices and five two-panel rank plots.

## Submission

Create no jobs while inspecting the setup. To submit all dependency chains:

```bash
bash ablations/submit_all.sh
```

If Perspective/OpenAI jobs must wait behind an existing rate-limited API job, supply its live job ID:

```bash
API_AFTER_JOB_ID=<live_job_id> bash ablations/submit_all.sh
```

`OPENAI_API_KEY` must be present in the submission environment for GPT-5 Nano. At least one configured Perspective key must be available for Perspective labeling.

The Llama-70B submission requests four H200 GPUs. The two Ministral submissions request one H200 each; edit or override those command-line resource flags in `submit_all.sh` if the cluster's available GPU inventory differs.
