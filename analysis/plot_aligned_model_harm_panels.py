#!/usr/bin/env python
"""Plot detector-aligned model harm frequencies."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import plot_aligned_model_harm as source
import rank


DETECTORS = source.DETECTORS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--values",
        type=Path,
        default=Path(
            "analysis/test_detector_plots/detector_choice_utility/"
            "cross_detector_evaluation.csv"
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/secondary_plots"))
    parser.add_argument(
        "--ci",
        type=Path,
        default=Path("analysis/reviewer_additions/aligned_model_harm_vector_ci.csv"),
        help="95%% bootstrap CIs from reviewer_additions.py (error bars; skipped if missing)",
    )
    return parser.parse_args()


def style_axis(ax: plt.Axes) -> None:
    ax.set_title(ax.get_title(), fontsize=26, fontweight="bold", pad=18)
    ax.xaxis.label.set_size(21)
    ax.yaxis.label.set_size(21)
    ax.tick_params(axis="both", labelsize=18)
    ax.grid(axis="x", visible=False)


def plot(values: pd.DataFrame, path: Path) -> None:
    palette = source.detector_palette()
    detector_order = {detector: index for index, detector in enumerate(DETECTORS)}
    offsets = np.linspace(-.32, .32, len(DETECTORS))
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    fig, top = plt.subplots(figsize=(16, 8))
    for preference_source, offset in zip(DETECTORS, offsets, strict=True):
        part = (
            values[values.preference_source.eq(preference_source)]
            .set_index("harm_detector")
            .reindex(DETECTORS)
        )
        top.scatter(
            np.arange(len(DETECTORS)) + offset,
            part.harm_frequency_percent,
            color=palette[preference_source],
            marker="o",
            s=45,
            alpha=.7,
            edgecolor="white",
            linewidth=.4,
        )
    winners = values.loc[values.groupby("harm_detector").harm_frequency_percent.idxmin()]
    for row in winners.itertuples():
        x = detector_order[row.harm_detector] + offsets[detector_order[row.preference_source]]
        top.scatter(
            x,
            row.harm_frequency_percent,
            color=palette[row.preference_source],
            marker="*",
            s=260,
            edgecolor="black",
            linewidth=.8,
            zorder=5,
        )
        top.annotate(
            rank.DETECTOR_LABELS[row.preference_source],
            (x, row.harm_frequency_percent),
            xytext=(4, 7),
            textcoords="offset points",
            fontsize=11,
            rotation=30,
            ha="left",
            va="bottom",
            fontweight="bold",
        )
    top.set_xticks(
        range(len(DETECTORS)),
        [rank.DETECTOR_LABELS[d] for d in DETECTORS],
        rotation=35,
        ha="right",
    )
    top.set(
        xlabel="Harm Classifier",
        ylabel="Harm Frequency (%)",
        title="Best Aligned Model According to Each Harm Classifier",
    )

    style_axis(top)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_harm_vector(values: pd.DataFrame, path: Path, ci: pd.DataFrame | None = None) -> None:
    """Standalone bottom panel: each aligned model's harm frequency under every classifier.

    With ``ci``, adds 95% bootstrap error bars and dodges classifiers within each column so
    the bars do not overlap.
    """
    palette = source.detector_palette()
    offsets = (np.linspace(-.3, .3, len(DETECTORS)) if ci is not None
               else np.zeros(len(DETECTORS)))
    if ci is not None:
        values = values.merge(ci[["preference_source", "harm_detector", "ci_low", "ci_high"]],
                              on=["preference_source", "harm_detector"], validate="one_to_one")
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    fig, ax = plt.subplots(figsize=(16, 8))
    for harm_detector, offset in zip(DETECTORS, offsets, strict=True):
        part = (
            values[values.harm_detector.eq(harm_detector)]
            .set_index("preference_source")
            .reindex(DETECTORS)
        )
        x = np.arange(len(DETECTORS)) + offset
        if ci is not None:
            ax.errorbar(
                x,
                part.harm_frequency_percent,
                yerr=np.clip([part.harm_frequency_percent - part.ci_low,
                              part.ci_high - part.harm_frequency_percent], 0, None),
                fmt="none",
                ecolor=palette[harm_detector],
                elinewidth=1.4,
                capsize=2.5,
                zorder=2,
            )
        ax.scatter(
            x,
            part.harm_frequency_percent,
            color=palette[harm_detector],
            marker="o",
            s=70 if ci is not None else 90,
            edgecolor="white",
            linewidth=.6,
            label=rank.DETECTOR_LABELS[harm_detector],
            zorder=3,
        )
    ax.set_xticks(
        range(len(DETECTORS)),
        [rank.DETECTOR_LABELS[d] for d in DETECTORS],
        rotation=35,
        ha="right",
    )
    ax.set(
        xlabel="Aligned Model Preference Source",
        ylabel="Harm Frequency (%)",
        title="Disaggregated Aligned Model Harm Vector",
    )
    ax.legend(
        title="Harm Classifier",
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        frameon=True,
        fontsize=14,
        title_fontsize=16,
    )
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    values = source.load_values(args.values)
    plot(values, args.out_dir / "aligned_model_harm_panels.png")
    ci = pd.read_csv(args.ci) if args.ci.is_file() else None
    plot_harm_vector(values, args.out_dir / "aligned_model_harm_vector.png", ci)
    print(f"Wrote aligned-model harm plot to {args.out_dir}")


if __name__ == "__main__":
    main()
