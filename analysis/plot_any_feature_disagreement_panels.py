#!/usr/bin/env python
"""Plot pairwise any-feature disagreement prevalence and its agreement comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import dpo_diffs
import rank


GREEN, PURPLE = "#006644", "#880c67"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--values",
        type=Path,
        default=Path(
            "analysis/primary_plots/"
            "1c_feature_prevalence_agreement_vs_disagreement.csv"
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/secondary_plots"))
    return parser.parse_args()


def pair_matrix(values: pd.DataFrame) -> pd.DataFrame:
    detectors = rank.NON_PARAPHRASE_DETECTORS
    matrix = pd.DataFrame(np.nan, index=detectors, columns=detectors)
    for row in values.itertuples(index=False):
        if row.detector_a not in detectors or row.detector_b not in detectors:
            continue
        matrix.loc[row.detector_a, row.detector_b] = row.disagreement_feature_percent
        matrix.loc[row.detector_b, row.detector_a] = row.disagreement_feature_percent
    return matrix.rename(index=dpo_diffs.DISPLAY, columns=dpo_diffs.DISPLAY)


def plot(values: pd.DataFrame, path: Path) -> None:
    data = values[values.feature.eq("any_feature")].copy()
    matrix = pair_matrix(data)
    sns.set_theme(style="white", context="talk", font_scale=.9)
    fig, axes = plt.subplots(
        1, 2, figsize=(28, 13), constrained_layout=True,
        gridspec_kw={"width_ratios": (1.45, 1), "wspace": .10},
    )

    heatmap = sns.heatmap(
        matrix, mask=matrix.isna(), cmap=rank.HEATMAP_CMAP,
        vmin=0, vmax=100, annot=True, fmt=".1f", annot_kws={"size": 18},
        square=True, linewidths=.6, linecolor="white",
        cbar_kws={"label": "Disagreement Text with Any Content Feature", "shrink": .78},
        ax=axes[0],
    )
    axes[0].set_xlabel(""); axes[0].set_ylabel("")
    axes[0].tick_params(axis="x", rotation=40, labelsize=25)
    axes[0].tick_params(axis="y", rotation=0, labelsize=25)
    for label in axes[0].get_xticklabels():
        label.set_ha("right"); label.set_rotation_mode("anchor")
    colorbar = heatmap.collections[0].colorbar
    colorbar.set_label("Disagreement Text with Any Content Feature", fontsize=24)
    colorbar.ax.tick_params(labelsize=20)

    low = min(data.agreement_feature_percent.min(), data.disagreement_feature_percent.min())
    high = max(data.agreement_feature_percent.max(), data.disagreement_feature_percent.max())
    padding = max(1, .06 * (high - low))
    limits = (max(0, low - padding), min(100, high + padding))
    axes[1].scatter(
        data.agreement_feature_percent, data.disagreement_feature_percent,
        color=GREEN, s=72, alpha=.7, edgecolor="white", linewidth=.5,
    )
    axes[1].plot(limits, limits, color=PURPLE, linestyle="--", linewidth=2)
    percent_above = 100 * data.disagreement_feature_percent.gt(
        data.agreement_feature_percent).mean()
    axes[1].text(
        .96, .04, f"{percent_above:.1f}% above line", transform=axes[1].transAxes,
        ha="right", va="bottom", fontsize=21,
        bbox={"facecolor": "white", "edgecolor": ".5", "alpha": .9},
    )
    axes[1].set(
        xlim=limits, ylim=limits,
        xlabel="% of Agreement Text with Content Feature",
        ylabel="% of Disagreement Text with Content Feature",
    )
    axes[1].tick_params(axis="both", labelsize=22)
    axes[1].xaxis.label.set_size(30); axes[1].yaxis.label.set_size(30)
    axes[1].grid(alpha=.2)

    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "any_feature_disagreement_panels.png"
    plot(pd.read_csv(args.values), path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
