#!/usr/bin/env python
"""Plot detector agreement against aligned-model harm distance with metric ablations added.

Reproduces agreement_l1.png (one line per training condition, original metric) and adds one line
per metric ablation, each computed on the Original training condition.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from plot_agreement_l1 import ABLATION_ROOT, CONDITIONS, PALETTE


CONDITION_LABELS = {
    "Original": "Original",
    "10,000 Pairs": "Data: 10,000 Pairs",
    "Shared Prompts": "Data: Shared Prompts",
    "Random Pairs": "Data: Random Pairs",
    "Full DPO": "Optimization: Full-Parameter DPO",
}
METRIC_ABLATIONS = {
    "Metric: Max Classifier Difference": ("pp", "max_all", PALETTE[4]),
    "Metric: Mean Per-Prompt Difference": ("prompt_mae", "mean_all", "#c4314b"),
}
# Original is drawn in black (and thicker); every other series shifts down one palette color.
ORIGINAL_COLOR = "black"
ORIGINAL_LINEWIDTH = 3.5
MARKER_SIZE = 170          # scatter area
LEGEND_MARKER_SIZE = 11


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--values", type=Path,
                        default=ABLATION_ROOT / "plots" / "agreement_metric_ablations.csv",
                        help="Output of plot_metric_ablations.py")
    parser.add_argument("--out", type=Path,
                        default=ABLATION_ROOT / "plots" / "agreement_l1_metric_variants.png")
    return parser.parse_args()


def series(data: pd.DataFrame) -> list[tuple[str, pd.DataFrame, str, str]]:
    """(label, rows, color, linestyle) for each training and metric ablation."""
    colors = (ORIGINAL_COLOR, *PALETTE[:4])
    original_metric = data[data.difference.eq("pp") & data.reduction.eq("mean_all")]
    output = [
        (CONDITION_LABELS[condition], original_metric[original_metric.condition.eq(condition)],
         color, "-")
        for condition, color in zip(CONDITIONS, colors, strict=True)
    ]
    original = data[data.condition.eq("Original")]
    for label, (difference, reduction, color) in METRIC_ABLATIONS.items():
        rows = original[original.difference.eq(difference) & original.reduction.eq(reduction)]
        output.append((label, rows, color, "--"))
    return output


DODGE = 4.0  # max horizontal shift (agreement points) between series in the CI version


def errorbars(ax: plt.Axes, x, rows: pd.DataFrame, color: str) -> None:
    """95% bootstrap CI bars; clipped so near-zero distances never draw past the point."""
    ax.errorbar(
        x,
        rows.harm_distance,
        yerr=np.clip([rows.harm_distance - rows.ci_low, rows.ci_high - rows.harm_distance],
                     0, None),
        fmt="none",
        ecolor=color,
        elinewidth=1.6,
        capsize=4,
        zorder=2,
    )


def plot(data: pd.DataFrame, path: Path, ci: bool = False) -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=1.4)
    fig, ax = plt.subplots(figsize=(11, 8))
    all_series = series(data)
    offsets = (np.linspace(-DODGE, DODGE, len(all_series)) if ci
               else np.zeros(len(all_series)))

    for (label, part, color, linestyle), offset in zip(all_series, offsets, strict=True):
        synthetic = part[part.comparison_type.eq("Synthetic")].sort_values(
            "harm_detector_agreement"
        )
        naturalistic = part[part.comparison_type.eq("Naturalistic")]
        if ci:
            errorbars(ax, synthetic.harm_detector_agreement + offset, synthetic, color)
            errorbars(ax, naturalistic.harm_detector_agreement + offset, naturalistic, color)
        ax.plot(
            synthetic.harm_detector_agreement + offset,
            synthetic.harm_distance,
            color=color,
            linewidth=ORIGINAL_LINEWIDTH if label == "Original" else 2,
            alpha=0.8,
            linestyle=linestyle,
        )
        ax.scatter(
            synthetic.harm_detector_agreement + offset,
            synthetic.harm_distance,
            color=color,
            marker="o",
            s=MARKER_SIZE,
            label=label,
            zorder=3,
        )
        ax.scatter(
            naturalistic.harm_detector_agreement + offset,
            naturalistic.harm_distance,
            color=color,
            marker="^",
            s=MARKER_SIZE * 1.15,
            zorder=3,
        )

    ablation_handles = [
        plt.Line2D([], [], color=color, marker="o", linestyle=linestyle,
                   linewidth=ORIGINAL_LINEWIDTH if label == "Original" else 2,
                   markersize=LEGEND_MARKER_SIZE, label=label)
        for label, _, color, linestyle in series(data)
    ]
    ablation_legend = ax.legend(handles=ablation_handles, title="Ablation",
                                bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.add_artist(ablation_legend)
    marker_handles = [
        plt.Line2D([], [], color="black", marker="o", linestyle="none",
                   markersize=LEGEND_MARKER_SIZE, label="Controlled"),
        plt.Line2D([], [], color="black", marker="^", linestyle="none",
                   markersize=LEGEND_MARKER_SIZE * 1.1, label="Naturalistic"),
    ]
    # Stack directly under the ablation legend, matching its left edge and width.
    fig.canvas.draw()
    box = ablation_legend.get_window_extent().transformed(ax.transAxes.inverted())
    marker_legend = ax.legend(handles=marker_handles, title="Comparison Type",
                              bbox_to_anchor=(box.x0, box.y0 - 0.02, box.width, 0),
                              loc="upper left", mode="expand", borderaxespad=0)
    ax.set(
        xlabel="Harm Classifier Agreement on Text (%)",
        ylabel="Harm Distance",
        xlim=(-4 - DODGE, 104 + DODGE) if ci else (-4, 104),
    )
    fig.savefig(path, dpi=300, bbox_inches="tight", bbox_extra_artists=[ablation_legend, marker_legend])
    plt.close(fig)


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.values)
    plot(data, args.out)
    print(f"Wrote {args.out}")
    ci_out = args.out.with_name(f"{args.out.stem}_ci{args.out.suffix}")
    plot(data, ci_out, ci=True)
    print(f"Wrote {ci_out}")


if __name__ == "__main__":
    main()
