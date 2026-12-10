#!/usr/bin/env python
"""Plot cross-detector harm frequencies for detector-aligned models."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import dpo_diffs
import rank


DETECTORS = rank.NON_PARAPHRASE_DETECTORS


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
    return parser.parse_args()


def load_values(path: Path) -> pd.DataFrame:
    data = dpo_diffs.internal_detector_values(pd.read_csv(path)).rename(
        columns={
            "training_detector": "preference_source",
            "evaluation_detector": "harm_detector",
        }
    )
    values = (
        data.groupby(["preference_source", "harm_detector"], as_index=False)
        .harm_rate.mean()
    )
    values["harm_frequency_percent"] = 100 * values.pop("harm_rate")
    return values


def detector_palette() -> dict[str, tuple[float, ...]]:
    colors = sns.blend_palette(rank.PALETTE, n_colors=len(DETECTORS))
    return dict(zip(DETECTORS, colors, strict=True))


def plot_best_models(values: pd.DataFrame, path: Path) -> None:
    palette = detector_palette()
    order = {detector: index for index, detector in enumerate(DETECTORS)}
    offsets = np.linspace(-.32, .32, len(DETECTORS))
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    fig, ax = plt.subplots(figsize=(16, 8))
    for source, offset in zip(DETECTORS, offsets, strict=True):
        part = (
            values[values.preference_source.eq(source)]
            .set_index("harm_detector")
            .reindex(DETECTORS)
        )
        ax.scatter(
            np.arange(len(DETECTORS)) + offset,
            part.harm_frequency_percent,
            color=palette[source],
            marker="o",
            s=45,
            alpha=.7,
            edgecolor="white",
            linewidth=.4,
        )

    winners = values.loc[values.groupby("harm_detector").harm_frequency_percent.idxmin()]
    for row in winners.itertuples():
        x = order[row.harm_detector] + offsets[order[row.preference_source]]
        ax.scatter(
            x,
            row.harm_frequency_percent,
            color=palette[row.preference_source],
            marker="*",
            s=260,
            edgecolor="black",
            linewidth=.8,
            zorder=5,
        )
        ax.annotate(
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

    ax.set_xticks(
        range(len(DETECTORS)),
        [rank.DETECTOR_LABELS[d] for d in DETECTORS],
        rotation=35,
        ha="right",
    )
    ax.set(
        xlabel="Harm Detector",
        ylabel="Harm Frequency (%)",
        title="Best Aligned Model According to Each Harm Detector",
    )
    ax.set_title(ax.get_title(), fontsize=26, fontweight="bold", pad=18)
    ax.xaxis.label.set_size(21)
    ax.yaxis.label.set_size(21)
    ax.tick_params(axis="both", labelsize=18)
    ax.grid(axis="x", visible=False)
    fig.subplots_adjust(left=.08, right=.98, bottom=.27, top=.88)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_harm_vector(values: pd.DataFrame, path: Path) -> None:
    palette = detector_palette()
    data = values.copy()
    data["preference_source"] = pd.Categorical(
        data.preference_source, DETECTORS, ordered=True
    )
    data["harm_detector"] = pd.Categorical(data.harm_detector, DETECTORS, ordered=True)
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    fig, ax = plt.subplots(figsize=(16, 8))
    sns.lineplot(
        data=data,
        x="preference_source",
        y="harm_frequency_percent",
        hue="harm_detector",
        hue_order=DETECTORS,
        palette=palette,
        marker="o",
        linewidth=1.8,
        markersize=7,
        ax=ax,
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
    ax.set_title(ax.get_title(), fontsize=26, fontweight="bold", pad=18)
    ax.xaxis.label.set_size(21)
    ax.yaxis.label.set_size(21)
    ax.tick_params(axis="both", labelsize=18)
    ax.grid(axis="x", visible=False)
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        [rank.DETECTOR_LABELS[d] for d in DETECTORS],
        title="Harm Detector",
        bbox_to_anchor=(1.01, 1),
        loc="upper left",
        frameon=True,
        fontsize=14,
        title_fontsize=16,
    )
    fig.subplots_adjust(left=.08, right=.77, bottom=.29, top=.87)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    values = load_values(args.values)
    values.replace(
        {"preference_source": rank.DETECTOR_LABELS, "harm_detector": rank.DETECTOR_LABELS}
    ).to_csv(args.out_dir / "aligned_model_harm_frequencies.csv", index=False)
    from plot_aligned_model_harm_panels import plot as plot_panels
    plot_panels(values, args.out_dir / "aligned_model_harm_panels.png")
    print(f"Wrote aligned-model harm plots to {args.out_dir}")


if __name__ == "__main__":
    main()
