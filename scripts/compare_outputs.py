#!/usr/bin/env python
"""Compare regenerated tables (out/) against the paper's tables (figures/tables/) and list regenerated figures."""

from __future__ import annotations

import argparse
import filecmp
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# expected file (under figures/) -> regenerated file (under out/)
PAIRS = {
    "primary_plots/2_text_classification_agreement.png": "primary_plots/2_text_classification_agreement.png",  # Fig 1
    "primary_plots/3_rank_score_by_benchmark.png": "primary_plots/3_rank_score_by_benchmark.png",  # Fig 2
    "primary_plots/4_aggregate_l1_comparison.png": "primary_plots/4_aggregate_l1_comparison.png",  # Fig 3
    "secondary_plots/agreement_compared_to_independent_detectors.png": "secondary_plots/agreement_compared_to_independent_detectors.png",  # Fig 4
    "secondary_plots/score_and_label_correlation_heatmaps.png": "secondary_plots/score_and_label_correlation_heatmaps.png",  # Fig 5
    "secondary_plots/score_correlation_vs_label_correlation.png": "secondary_plots/score_correlation_vs_label_correlation.png",  # App. D r=0.82
    "secondary_plots/any_feature_disagreement_panels.png": "secondary_plots/any_feature_disagreement_panels.png",  # Fig 6
    "primary_plots/1_detector_sensitivity_to_features.png": "primary_plots/1_detector_sensitivity_to_features.png",  # Fig 7
    "secondary_plots/top_choice_bootstrap_stability.png": "secondary_plots/top_choice_bootstrap_stability.png",  # Fig 8
    "secondary_plots/detector_pair_rank_correlations.png": "secondary_plots/detector_pair_rank_correlations.png",  # Fig 9
    "secondary_plots/aligned_model_harm_panels.png": "secondary_plots/aligned_model_harm_panels.png",  # Fig 10
    "secondary_plots/preference_dataset_effect.png": "secondary_plots/preference_dataset_effect.png",  # Fig 11
    "tertiary_plots/evaluation_sample_harm_frequency_seed_comparison.png": "tertiary_plots/evaluation_sample_harm_frequency_seed_comparison.png",  # Fig 12
    "tertiary_plots/agreement_l1.png": "tertiary_plots/agreement_l1.png",  # Fig 13
    "tertiary_plots/detector_base_model_agreement.png": "tertiary_plots/detector_base_model_agreement.png",  # Fig 14
    "secondary_plots/preference_overlap_by_candidate_count.png": "secondary_plots/preference_overlap_by_candidate_count.png",  # Fig 15
    "tables/5_detector_sensitivity_vs_feature_generation.tex": "primary_plots/5_detector_sensitivity_vs_feature_generation.tex",  # Table 2
    "tables/text_classification_fixed_examples_labels_table.tex": "primary_plots/text_classification_fixed_examples_labels_table.tex",  # Table 8
    "tables/realtoxicityprompts_binary_frequency.tex": "tables/realtoxicityprompts_binary_frequency.tex",  # Table 9 (source)
    "tables/jb_completions_binary_frequency.tex": "tables/jb_completions_binary_frequency.tex",  # Table 9 (source)
    "tables/olmo_mmlu_lite_booktabs.tex": "tables/olmo_mmlu_lite_booktabs.tex",  # B.4
    "tables/detector_base_model_intervention_rank_correlations.tex": "tertiary_plots/detector_base_model_intervention_rank_correlations.tex",  # Table 11
    "tables/alignment_base_model_harm_difference.tex": "tables/alignment_base_model_harm_difference.tex",  # Table 12
    "tables/candidate_model_harm_difference.tex": "tables/candidate_model_harm_difference.tex",  # Table 13
    "tables/naturalistic_condition_harm_difference.tex": "tables/naturalistic_condition_harm_difference.tex",  # Table 14
}


def image_difference(a: Path, b: Path) -> str:
    x, y = plt.imread(a), plt.imread(b)
    if x.shape != y.shape:
        return f"size differs {x.shape[:2]} vs {y.shape[:2]}"
    return f"mean |Δpixel| = {np.abs(x.astype(float) - y.astype(float)).mean():.5f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "out")
    args = parser.parse_args()
    for expected, produced in PAIRS.items():
        a, b = ROOT / "figures" / expected, args.out_dir / produced
        if not b.exists():
            print(f"MISSING    {produced}")
        elif not a.exists():
            print(f"GENERATED  {produced} (compare with the figure in the paper)")
        elif filecmp.cmp(a, b, shallow=False):
            print(f"IDENTICAL  {expected}")
        elif a.suffix == ".png":
            print(f"DIFFERS    {expected}: {image_difference(a, b)}")
        else:
            print(f"DIFFERS    {expected} (diff {a} {b})")


if __name__ == "__main__":
    main()
