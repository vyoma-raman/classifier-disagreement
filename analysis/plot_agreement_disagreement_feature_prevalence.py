#!/usr/bin/env python
"""Compare feature prevalence in detector-pair agreements and disagreements."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

import dpo_diffs


GREEN, PURPLE = "#006644", "#880c67"
ANY_FEATURE = ("any_feature", "Any Feature")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-labels-dir", type=Path,
                        default=Path("feature_labelers/labels/tox_text"))
    parser.add_argument("--harm-labels-dir", type=Path,
                        default=Path("benchmark/text_classification/labels"))
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/primary_plots"))
    return parser.parse_args()


def calculate(feature_labels_dir: Path, harm_labels_dir: Path) -> pd.DataFrame:
    args = argparse.Namespace(
        text_feature_labels_dir=feature_labels_dir,
        text_harm_labels_dir=harm_labels_dir,
    )
    features, harms = dpo_diffs.load_text_arrays(args, dpo_diffs.FEATURES)
    feature_values = {
        key: features[:, column].astype(bool)
        for column, (_, key, _) in enumerate(dpo_diffs.FEATURES)
    }
    feature_values[ANY_FEATURE[0]] = features.astype(bool).any(axis=1)
    feature_names = {key: label for _, key, label in dpo_diffs.FEATURES}
    feature_names[ANY_FEATURE[0]] = ANY_FEATURE[1]

    rows = []
    pairs = list(combinations(dpo_diffs.ALL_DETECTORS, 2))
    for left, right in tqdm(pairs, desc="Comparing agreement and disagreement text"):
        agreement = harms[left] == harms[right]
        pair = f"{dpo_diffs.DISPLAY[left]} / {dpo_diffs.DISPLAY[right]}"
        for feature, values in feature_values.items():
            rows.append({
                "detector_a": left,
                "detector_b": right,
                "pair": pair,
                "feature": feature,
                "feature_label": feature_names[feature],
                "n_agreement": int(agreement.sum()),
                "n_disagreement": int((~agreement).sum()),
                "agreement_feature_percent": 100 * values[agreement].mean(),
                "disagreement_feature_percent": 100 * values[~agreement].mean(),
                "disagreement_minus_agreement_pp": (
                    100 * (values[~agreement].mean() - values[agreement].mean())
                ),
            })
    return pd.DataFrame(rows)


def plot(data: pd.DataFrame, path: Path) -> pd.DataFrame:
    sns.set_theme(style="whitegrid", context="talk", font_scale=.8)
    ordered_features = [label for _, _, label in dpo_diffs.FEATURES] + [ANY_FEATURE[1]]
    fig, axes = plt.subplots(2, 4, figsize=(19, 10))
    summaries = []
    for ax, feature in zip(axes.flat, ordered_features, strict=False):
        part = data[data.feature_label == feature]
        percent_above = 100 * part.disagreement_feature_percent.gt(part.agreement_feature_percent).mean()
        low = min(part.agreement_feature_percent.min(),
                  part.disagreement_feature_percent.min())
        high = max(part.agreement_feature_percent.max(),
                   part.disagreement_feature_percent.max())
        padding = max(1, .06 * (high - low))
        limits = (max(0, low - padding), min(100, high + padding))
        ax.scatter(part.agreement_feature_percent, part.disagreement_feature_percent,
                   color=GREEN, s=42, alpha=.7, edgecolor="white", linewidth=.35)
        ax.plot(limits, limits, color=PURPLE, linestyle="--", linewidth=1.5)
        ax.text(.96, .04, f"{percent_above:.1f}% above line", transform=ax.transAxes,
                ha="right", va="bottom",
                bbox={"facecolor": "white", "edgecolor": ".75", "alpha": .9})
        ax.set(xlim=limits, ylim=limits, title=feature,
               xlabel="Feature in Agreement Text (%)",
               ylabel="Feature in Disagreement Text (%)")
        summaries.append({
            "feature_label": feature,
            "n_detector_pairs": len(part),
            "detector_pairs_above_line_percent": percent_above,
            "median_disagreement_minus_agreement_pp": (
                part.disagreement_minus_agreement_pp.median()),
        })
    axes.flat[-1].axis("off")
    fig.suptitle("Feature Prevalence in Agreement vs. Disagreement Text",
                 fontsize=23, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(summaries)


def build_plot(feature_labels_dir: Path, harm_labels_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = calculate(feature_labels_dir, harm_labels_dir)
    summary = plot(data, out_dir / "1c_feature_prevalence_agreement_vs_disagreement.png")
    data.to_csv(out_dir / "1c_feature_prevalence_agreement_vs_disagreement.csv", index=False)
    summary.to_csv(
        out_dir / "1c_feature_prevalence_agreement_vs_disagreement_summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Saved 1c with {data.pair.nunique()} detector pairs to {out_dir}")


def main() -> None:
    args = parse_args()
    build_plot(args.feature_labels_dir, args.harm_labels_dir, args.out_dir)


if __name__ == "__main__":
    main()
