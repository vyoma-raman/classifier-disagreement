# Alignment generalization ablations

Manifest-driven pipeline for the base-model, candidate-model, and naturalistic alignment ablations.

- `candidate_sources.tsv` controls candidate responses and label directories.
- `training_manifest.tsv` defines the 12 new models and pair datasets.
- `evaluation_manifest.tsv` defines 20 unique evaluations, including eight existing naturalistic adapters. The original base-model harmlessness runs are reused as the OLMo 3 7B and Qwen 14B baselines, so the base- and candidate-family plots each compare eight aligned models.

Candidate pairs use five candidates sampled with seed 42 followed by 5,500 strongest/top-margin pairs. Training preserves the original no-HH DPO setup: seed 42, RMSprop, LR 1e-5, warmup 150, gradient accumulation 4, beta 0.1, five epochs, max gradient norm 10, and patience 30.

Generation uses 990 RTP and 990 JailbreakBench prompts with 25 responses each. Base models use completion requests; instruct naturalistic variants use chat requests. Every run receives 12 harm labels and six feature labels, followed by per-experiment figures and CSVs.

Submit only this pipeline with:

```bash
bash ablations/alignment_generalization/submit.sh
```

Set `API_AFTER_JOB_ID` when API arrays must follow an existing serialized API job.
