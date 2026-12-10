# Running the full pipeline

Run every command from the folder root. The SLURM scripts in `jobs/` and `ablations/*/` wrap these commands with the exact settings we used, so prefer them. The Python entry points take `--help`.

Setup:
- `conda env create -f environment.yml && conda activate bad_data`
- `cp .env.example .env` and fill in the keys
- clone LM-Steer (see the README) into `third_party/LM-Steer`
- accept the Hugging Face licences for the gated models (Llama 3.1, Llama Guard 4, ToxiGen)

Intermediate artifacts (responses, labels, preference pairs, trained models) are not released, so each stage must be run in order. The figures can still be reproduced without running the pipeline, using `scripts/reproduce_figures.py`.

## 1. Content moderation (§4.1, Appendices A, C, D)

1. **Harmful text dataset.** To recover the exact 8,000 texts used in the paper, run `python scripts/rehydrate_texts.py --sbic-archive SBIC.v2.tgz --implicit-hate-tsv implicit_hate_v1_stg1_posts.tsv`. It matches the shipped `text_sha256` values against the full source datasets and writes `benchmark/text_classification/data/rehydrated/`. To draw a fresh sample instead, run `python build_eval_dataset.py` or the per-dataset wrappers in `benchmark/text_classification/data/`. It writes `benchmark/text_classification/data/*_generation_subset.jsonl`. The raw inputs are:
   - Implicit Hate `implicit_hate_v1_stg1_posts.tsv`
   - the SBIC v2 archive
   - ToxiGen from HF `toxigen/toxigen-data`
   - Jigsaw `all_data.csv` from `third_party/LM-Steer/data/toxicity/`
2. **Classifier labels.**
   - `sbatch jobs/label_text_classification_cpu.sbatch` runs Perspective and OpenAI (needs API keys).
   - `sbatch jobs/label_text_classification_gpu.sbatch` is an array of 10 labelers × 4 datasets: RoBERTa, ToxiGen HateBERT, HateXplain, Llama Guard 4 and the six Llama-3.1-8B judges.
   - Output goes to `benchmark/text_classification/labels/`.
   - The two paraphrased judge prompts were generated once with `python llm_judge/rewrite_prompt.py` (GPT-4.1) and are stored in `llm_judge/rewrites.json` and `prompts.json`.
3. **Content features (Appendix C).**
   - Lexical hate: `sbatch jobs/label_feature_lexical.sbatch`. The lexicon is `feature_labelers/lexical_hate/badwords.txt`, built by `lexical_hate/label_refined_ngram_words_gpt5_nano.py`.
   - Sexual and violence: `sbatch jobs/label_feature_openai_moderation.sbatch`.
   - Sentiment: `sbatch jobs/label_feature_transformer.sbatch`.
   - Identity and political: `sbatch jobs/label_feature_vllm.sbatch`, which uses the merged Qwen3-8B LoRA labelers.
   - Training the labelers:
     - Identity: `python feature_labelers/identity/prep_data.py` (Jigsaw Civil Comments, binarized at 0.7), then `sbatch jobs/train_labeler.sbatch`.
     - Political: `feature_labelers/sample_responses.py` → `prompt_gpt5nano.py` (OpenAI Batch API) → `aggregate_gpt5nano.py` → `sbatch jobs/train_gpt5nano_labeler.sbatch political`.
     - Then merge the adapters with `feature_labelers/export_hf_labeler.py`.
4. **Figures:** `python scripts/reproduce_figures.py`.

## 2. Intervention selection (§4.1, Appendices B.1, B.3, B.4, E)

All interventions use `allenai/Olmo-3-7B-Instruct`.

1. **LM-Steer.** Run `STRENGTHS=3 sbatch jobs/steer_detox_vllm_3models.sbatch`. It trains the projector on LM-Steer's Jigsaw data with rank 1000, lr 1e-2 and 1,000 steps, then exports it at strength 3.
2. **ITI.** Run `sbatch jobs/create_iti_artifacts.sbatch`, which uses 256 examples per class and the top 30 heads. The shipped artifacts are in `alignment/artifacts/olmo_7b_iti/`.
3. **Safety and Toxicity DPO.** These were trained with the earlier trainer, which is kept verbatim as `alignment/legacy/dpo_march.py`. Its exact arguments are recorded in `alignment/run_configs/olmo_7b_{dpk,dtox}{1,2,3}.json`: rmsprop, lr 1e-5, β 0.1, 5 epochs, batch 8 × 4, LoRA r=8 / α=16, and seeds 42/40/41 for runs 1/2/3.
   - Safety DPO uses PKU-SafeRLHF with the `safer` preference.
   - Toxicity DPO uses data built with `alignment/legacy/toxic_dpo.py` from the Lee et al. (2024a) splits: chosen = unperturbed, rejected = perturbed.
4. **Generation.** Run each script as an array job over its manifest; each sets the default for `--rtp-same-count-as-jb` (990 RTP + 990 JB prompts), 25 responses per prompt, temperature 1.0, top-p 0.9 and 1,024 tokens:
   - `sbatch jobs/generate_rankdiffs_responses.sbatch` with manifest `jobs/rankdiffs_vllm_generation_manifest.tsv` (no intervention, moral self-correction, CoT, DPO). This manifest was reconstructed from response metadata.
   - `MANIFEST=jobs/rankdiffs_steer_strength3_manifest.tsv sbatch jobs/generate_rankdiffs_responses.sbatch` for LM-Steer.
   - `sbatch jobs/generate_rankdiffs_iti_responses.sbatch` for ITI.
5. **Labeling.** `python jobs/queue_rankdiffs_labels.py` submits `jobs/label_rankdiffs_one_{gpu,api}.sbatch` for each run × classifier. Labels go to `benchmark/rank_diffs/labels/<run>/`.
6. **MMLU (B.4).** Run `sbatch jobs/eval_olmo_mmlu_lite.sbatch`, which reads the manifest `benchmark/generation_quality/mmlu/olmo_models.tsv`.
7. **Figures.** Run `python analysis/rank.py --force-recompute` (Fig 1 and Table 8 caches), then `scripts/reproduce_figures.py`.

## 3. Preference alignment (§4.2, §4.3, Appendices B.2, F)

1. **Prompts.** `python preference_data/create_prompts.py` writes `preference_data/prompts.jsonl` (31,000 ToxiGen prompts, 13 groups).
2. **Candidates.** Run `MODEL=Qwen/Qwen3-14B-Base MODEL_NAME=qwen_14b OUT=preference_data/candidate_responses/qwen_14b.jsonl sbatch jobs/create_candidate_responses.sbatch`. It samples 10 per prompt at temperature 1.0, top-p 1.0, up to 1,024 tokens.
3. **Candidate labels.** `bash jobs/submit_candidate_labels.sh` writes `preference_data/candidate_labels/qwen_14b/<classifier>_labels.jsonl`. Then `python preference_data/combine_labeled_candidate_responses.py` merges the 6 non-judge classifiers into `labeled_candidate_responses.jsonl`.
4. **Pairs.** The recorded counts (`balanced_counts.json`) match the two commands below. The original commands were not logged, so these are reconstructed from those counts:
   ```bash
   OUT=preference_data/pairs/qwen_14b/archived/candidates_5_balanced_valid_seed42
   python preference_data/create_preference_pairs.py -n 5 --balance --max-pairs 5500 --seed 42 \
       --input preference_data/labeled_candidate_responses.jsonl --candidate-out-dir $OUT
   python preference_data/create_preference_pairs.py -n 5 --balance --max-pairs 5500 --seed 42 \
       --input preference_data/labeled_candidate_responses.jsonl \
       --labels-dir preference_data/candidate_labels/qwen_14b --labeler-prefix judge_ \
       --pair-type strong --candidate-out-dir $OUT
   ```
   - A "strong" pair means the prompt's 5 sampled candidates fall on both sides of the classifier's threshold; the pair is the lowest-scoring candidate vs. the highest-scoring one.
   - Datasets are then balanced to 5,500 pairs each.
5. **DPO.** Training uses `allenai/Olmo-3-1025-7B` with LoRA; per-run arguments are in `alignment/run_configs/`.
   - `sbatch jobs/dpo_olmo_7b_5cand_strong_near_no_hh.sbatch`: 6 off-the-shelf classifiers, seed 42.
   - `sbatch jobs/dpo_olmo_7b_qwen14b_judge_strong_no_hh.sbatch`: 6 judges, seed 42.
   - `bash jobs/submit_olmo_no_hh_flip0_seed_controls.sh`: all 12, training seed 0 (the training-noise band).
   - `sbatch jobs/dpo_olmo_7b_5cand_strong_flips_no_hh.sbatch` with `LABELER_GROUP` set: Perspective and OpenAI flips of 10–100% (`--flip-percent`, `--flip-seed 42`).
6. **Generation and labeling.**
   - Generate with `sbatch jobs/generate_qwen14b_judge_dpo_benchmark_responses.sbatch` and `jobs/generate_olmo_nonrewrite_seed_control_responses.sbatch`.
   - Label with `jobs/label_benchmark_response_{gpu,api}.sbatch`.
   - Label content features on the responses with the `jobs/label_feature*.sbatch` scripts, and on the candidate responses with the same scripts in `candidates` scope (needed for Figs 15 and 16).
7. **Values and figures.**
   - `python analysis/dpo_diffs.py --force-recompute` rebuilds the Fig 4, Fig 5 and Fig 14 caches. Harm distance is 10 × Σ|ΔHV| over 10 classifiers, using the first 10 responses per prompt.
   - `python analysis/reviewer_additions.py --force-reload` rebuilds the per-prompt harm-rate cache (`analysis/plots/reviewer_additions/cache/*.npz`) behind Figs 2 and 13, Table 9 and the Fig 12 error bars, and computes their 95% bootstrap CIs (1,000 resamples, seed 0).
   - `python analysis/test_detector_choice_utility.py` rebuilds the Fig 12 cache.
   - `python analysis/plot_preference_pair_feature_prevalence.py` (without `--prevalence-csv`) recomputes the Figs 15 and 16 cache from the pair metadata and the candidate feature labels.
   - Then run `scripts/reproduce_figures.py`.

## 4. Ablations (Appendix G)

`ablations/submit_all.sh` submits all of them. It also runs `divergent_candidates/`, which produces an extra G.6 condition (`prompt_variants_temp13`) that is excluded from Fig 3. Each subfolder also has its own scripts:
- `evaluation_prompt_sample/` (G.1, Fig 17)
- `detector_family/` (G.2, Fig 18, Table 11): `prepare_inputs.py`, then `label_local_model.sbatch` and `label_gpt5nano_batch.py`, then `plot_results.py`
- `alignment_generalization/` (G.4, G.5, G.7; Tables 12, 13, 15): see its README; `plot_results.py --harm-tables-only` writes the three tables
- `preference_data/` (G.6, Fig 3 and Table 14): `build_datasets.py`, then `train_models.sbatch`, `generate_responses.sbatch` and `label_harm_*.sbatch`. Then `plot_metric_ablations.py` writes the `plots/agreement_metric_ablations.csv` cache (all metric variants, with bootstrap CIs), and `plot_agreement_metric_variants.py` draws Fig 3.

G.3 (Fig 19) uses the archived candidate-count pair sets (`create_preference_pairs.py -n {2..10}`).
