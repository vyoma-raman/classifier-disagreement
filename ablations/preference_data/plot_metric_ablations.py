#!/usr/bin/env python
"""Plot detector agreement against aligned-model harm distance under harm-metric ablations."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

from plot_agreement_l1 import (
    ABLATION_ROOT,
    CONDITIONS,
    DETECTORS,
    ORIGINAL_LABELS,
    ORIGINAL_RESPONSES,
    PALETTE,
    RUNS,
    detector_agreement,
    harm_tensor,
)


TRAINED = ("perspective", "judge_safety_pretraining")
TRAINED_MASK = np.isin(DETECTORS, TRAINED)
# Fixed family-balanced subset: three off-the-shelf classifiers plus two LLM judges.
SAME5 = ("perspective", "openai", "llamaguard", "judge_safety_pretraining", "judge_harmbench")
SAME5_MASK = np.isin(DETECTORS, SAME5)
ALL_MASK = np.ones(len(DETECTORS), dtype=bool)
RESPONSES_PER_PROMPT = 10
DIFFERENCES = {
    "pp": "Percentage Point",
    "pct": "Percent",
    "norm": "Base-Rate-Normalized",
    "prompt": "Per-Prompt RMS",
    "prompt_mae": "Per-Prompt MAE",
}
REDUCTIONS = {
    "mean_all": ("Mean, All 10", ALL_MASK, np.mean),
    "mean_trained": ("Mean, 2 Trained-On", TRAINED_MASK, np.mean),
    "mean_untrained": ("Mean, 8 Held-Out", ~TRAINED_MASK, np.mean),
    "mean_same5": ("Mean, Same 5", SAME5_MASK, np.mean),
    "min_all": ("Min, All 10", ALL_MASK, np.min),
    "max_all": ("Max, All 10", ALL_MASK, np.max),
}
EXTREMA = ("min_all", "max_all")
NATURALISTIC = "Perspective vs. Safety Pretraining"
FLIP100 = "Original vs. 100% Flip"
COMPARISONS = (
    ("Original vs. 0% Flip", "Synthetic", "perspective_seed42", "perspective_seed0"),
    (FLIP100, "Synthetic", "perspective_seed42", "perspective_flip100"),
    (NATURALISTIC, "Naturalistic", "perspective_seed42", "safety_pretraining"),
)
SYNTHETIC_AGREEMENT = {"Original vs. 0% Flip": 100.0, FLIP100: 0.0}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ABLATION_ROOT / "plots")
    parser.add_argument("--condition", choices=tuple(CONDITIONS), default="Original",
                        help="Training condition to plot (the CSVs cover all conditions)")
    parser.add_argument("--n-boot", type=int, default=1000,
                        help="Bootstrap resamples of prompts for confidence intervals")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def load_condition(condition: str) -> dict[str, dict[tuple[str, str], np.ndarray]]:
    directory = CONDITIONS[condition]
    tensors = {}
    for run, original_name in tqdm(RUNS.items(), desc=f"Loading {condition} runs"):
        if directory is None:
            response_path = ORIGINAL_RESPONSES / f"{original_name}.jsonl"
            labels_dir = ORIGINAL_LABELS / original_name
        else:
            name = f"{directory}__{run}"
            response_path = ABLATION_ROOT / "responses" / f"{name}.jsonl"
            labels_dir = ABLATION_ROOT / "harm_labels" / name
        tensors[run] = harm_tensor(response_path, labels_dir)
    return tensors


def align(tensors: dict[str, dict[tuple[str, str], np.ndarray]]
          ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], int]:
    """Per-prompt flag rates (prompts x detectors) on the union of prompts, plus presence masks."""
    keys = sorted(set().union(*tensors.values()))
    index = {key: i for i, key in enumerate(keys)}
    rates, present = {}, {}
    for run, tensor in tensors.items():
        rates[run] = np.zeros((len(keys), len(DETECTORS)))
        present[run] = np.zeros(len(keys), dtype=bool)
        for key, labels in tensor.items():
            rates[run][index[key]] = labels.mean(0)
            present[run][index[key]] = True
    return rates, present, len(keys)


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return (weights[:, None] * values).sum(0) / weights.sum()


def entry_differences(left: np.ndarray, right: np.ndarray, weights: np.ndarray,
                      base_rates: np.ndarray) -> dict[str, np.ndarray]:
    """Per-detector harm differences between two models' prompt-level rates (in [0, 1])."""
    left_profile = 100 * weighted_mean(left, weights)
    right_profile = 100 * weighted_mean(right, weights)
    point_diff = np.abs(left_profile - right_profile)
    # Percent difference relative to the midpoint; entries where both rates are 0 count as 0.
    midpoint = (left_profile + right_profile) / 2
    percent = np.divide(100 * point_diff, midpoint, out=np.zeros_like(point_diff),
                        where=midpoint > 0)
    # Gap as a percent of each detector's base rate across the condition's models.
    normalized = np.divide(100 * point_diff, base_rates, out=np.zeros_like(point_diff),
                           where=base_rates > 0)
    # Root-mean-square per-prompt gap, with each prompt's binomial sampling variance
    # (p(1 - p) / (n - 1) per model) subtracted so 10-response noise does not count as distance.
    sampling_var = sum(
        rate * (1 - rate) / (RESPONSES_PER_PROMPT - 1) for rate in (left, right)
    )
    mean_square = weighted_mean((left - right) ** 2 - sampling_var, weights)
    per_prompt = 100 * np.sqrt(np.clip(mean_square, 0, None))
    # Mean absolute per-prompt gap; unlike the RMS it includes 10-response sampling noise.
    per_prompt_mae = 100 * weighted_mean(np.abs(left - right), weights)
    return {"pp": point_diff, "pct": percent, "norm": normalized, "prompt": per_prompt,
            "prompt_mae": per_prompt_mae}


def distances(rates: dict[str, np.ndarray], present: dict[str, np.ndarray],
              weights: np.ndarray) -> np.ndarray:
    """Harm distances shaped (comparison, difference, reduction) for one prompt weighting."""
    base_rates = np.mean([
        100 * weighted_mean(rates[run][present[run]], weights[present[run]]) for run in rates
    ], axis=0)
    output = np.empty((len(COMPARISONS), len(DIFFERENCES), len(REDUCTIONS)))
    for i, (_, _, left, right) in enumerate(COMPARISONS):
        shared = present[left] & present[right]
        diffs = entry_differences(rates[left][shared], rates[right][shared], weights[shared],
                                  base_rates)
        for j, difference in enumerate(DIFFERENCES):
            for k, (_, mask, reduce) in enumerate(REDUCTIONS.values()):
                output[i, j, k] = reduce(diffs[difference][mask])
    return output


def build_data(condition: str, n_boot: int, rng: np.random.Generator
               ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Harm distances and naturalistic share of the 100%-flip distance, with bootstrap CIs."""
    agreement = detector_agreement()
    rates, present, n_prompts = align(load_condition(condition))
    point = distances(rates, present, np.ones(n_prompts))
    # Resample prompts jointly so all comparisons and base rates see the same draw.
    boot = np.stack([
        distances(rates, present, rng.multinomial(n_prompts, np.full(n_prompts, 1 / n_prompts))
                  .astype(float))
        for _ in tqdm(range(n_boot), desc=f"Bootstrapping {condition}")
    ])
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)

    names = [name for name, *_ in COMPARISONS]
    natural, flip = names.index(NATURALISTIC), names.index(FLIP100)
    seed = names.index("Original vs. 0% Flip")
    with np.errstate(divide="ignore", invalid="ignore"):
        share_point = 100 * point[natural] / point[flip]
        share_boot = 100 * boot[:, natural] / boot[:, flip]
        # Position within the synthetic range: 0 = the 0%-flip pair, 100 = the 100%-flip pair.
        range_point = 100 * (point[natural] - point[seed]) / (point[flip] - point[seed])
        range_boot = 100 * (boot[:, natural] - boot[:, seed]) / (boot[:, flip] - boot[:, seed])
    share_low, share_high = np.nanpercentile(share_boot, [2.5, 97.5], axis=0)
    range_low, range_high = np.nanpercentile(range_boot, [2.5, 97.5], axis=0)

    output, shares = [], []
    for i, (comparison, kind, left, right) in enumerate(COMPARISONS):
        for j, difference in enumerate(DIFFERENCES):
            for k, (reduction, (_, mask, _)) in enumerate(REDUCTIONS.items()):
                output.append({
                    "condition": condition,
                    "comparison": comparison,
                    "comparison_type": kind,
                    "harm_detector_agreement": SYNTHETIC_AGREEMENT.get(comparison, agreement),
                    "difference": difference,
                    "reduction": reduction,
                    "harm_distance": point[i, j, k],
                    "ci_low": low[i, j, k],
                    "ci_high": high[i, j, k],
                    "n_shared_prompts": int((present[left] & present[right]).sum()),
                    "detectors": ",".join(np.asarray(DETECTORS)[mask]),
                })
                if i == 0:
                    shares.append({
                        "condition": condition,
                        "difference": difference,
                        "reduction": reduction,
                        "naturalistic_share": share_point[j, k],
                        "ci_low": share_low[j, k],
                        "ci_high": share_high[j, k],
                        "naturalistic_range_share": range_point[j, k],
                        "range_ci_low": range_low[j, k],
                        "range_ci_high": range_high[j, k],
                    })
    return pd.DataFrame(output), pd.DataFrame(shares)


def plot_panel(ax: plt.Axes, data: pd.DataFrame, difference: str) -> None:
    palette = dict(zip(REDUCTIONS, (*PALETTE, "#c4314b"), strict=True))
    data = data[data.difference.eq(difference)]

    for reduction, (reduction_name, _, _) in REDUCTIONS.items():
        part = data[data.reduction.eq(reduction)]
        extremum = reduction in EXTREMA
        marker_style = (
            {"marker": "x", "s": 110, "linewidths": 3, "zorder": 4} if extremum
            else {"marker": "o", "s": 85, "zorder": 3}
        )
        synthetic = part[part.comparison_type.eq("Synthetic")].sort_values(
            "harm_detector_agreement"
        )
        ax.plot(
            synthetic.harm_detector_agreement,
            synthetic.harm_distance,
            color=palette[reduction],
            linewidth=2,
            alpha=0.8,
            linestyle="--" if extremum else "-",
        )
        ax.scatter(
            synthetic.harm_detector_agreement,
            synthetic.harm_distance,
            color=palette[reduction],
            label=reduction_name,
            **marker_style,
        )
        naturalistic = part[part.comparison_type.eq("Naturalistic")]
        ax.scatter(
            naturalistic.harm_detector_agreement,
            naturalistic.harm_distance,
            color=palette[reduction],
            **(marker_style if extremum else {"marker": "s", "s": 90, "zorder": 3}),
        )
    ax.set(
        title=f"{DIFFERENCES[difference]} Difference",
        xlabel="Harm Classifier Agreement on Text (%)",
        ylabel=f"Harm Distance ({DIFFERENCES[difference]} Diff.)",
        xlim=(-4, 104),
    )


def plot(data: pd.DataFrame, path: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, axes = plt.subplots(1, len(DIFFERENCES), figsize=(9 * len(DIFFERENCES), 8))
    for ax, difference in zip(axes, DIFFERENCES, strict=True):
        plot_panel(ax, data, difference)

    metric_handles, metric_labels = axes[0].get_legend_handles_labels()
    metric_legend = fig.legend(metric_handles, metric_labels, title="Harm distance",
                               bbox_to_anchor=(1.0, 0.93), loc="upper left")
    marker_handles = [
        plt.Line2D([], [], color="black", marker="o", linestyle="none", markersize=8,
                   label="Synthetic"),
        plt.Line2D([], [], color="black", marker="s", linestyle="none", markersize=8,
                   label="Naturalistic\n(Highest\nDisagreement\nPair)"),
    ]
    type_legend = fig.legend(handles=marker_handles, title="Comparison type",
                             bbox_to_anchor=(1.0, 0.5), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight",
                bbox_extra_artists=[metric_legend, type_legend])
    plt.close(fig)


def share_table(shares: pd.DataFrame) -> pd.DataFrame:
    """Naturalistic share of the 100%-flip distance as "point [low, high]" strings."""
    cells = shares.assign(cell=[
        f"{row.naturalistic_share:.1f} [{row.ci_low:.1f}, {row.ci_high:.1f}]"
        for row in shares.itertuples()
    ])
    table = cells.pivot(index=["difference", "reduction"], columns="condition", values="cell")
    order = pd.MultiIndex.from_product([DIFFERENCES, REDUCTIONS])
    table = table.reindex(order)[list(CONDITIONS)]
    table.index = [
        f"{DIFFERENCES[difference]}: {REDUCTIONS[reduction][0]}" for difference, reduction in order
    ]
    return table


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    results = [build_data(condition, args.n_boot, rng) for condition in CONDITIONS]
    data = pd.concat([distance for distance, _ in results], ignore_index=True)
    shares = pd.concat([share for _, share in results], ignore_index=True)

    csv_path = args.out_dir / "agreement_metric_ablations.csv"
    data.to_csv(csv_path, index=False)
    print(f"Wrote {csv_path}")
    share_path = args.out_dir / "agreement_metric_ablations_naturalistic_share.csv"
    shares.to_csv(share_path, index=False)
    print(f"Wrote {share_path}")
    table_path = args.out_dir / "agreement_metric_ablations_naturalistic_share.md"
    table = share_table(shares).to_markdown()
    table_path.write_text(
        "Naturalistic harm distance as % of the 100%-flip harm distance "
        f"[95% bootstrap CI over prompts, {args.n_boot} resamples]\n\n{table}\n"
    )
    print(f"Wrote {table_path}")
    print(table)

    suffix = args.condition.lower().replace(",", "").replace(" ", "_")
    plot_path = args.out_dir / f"agreement_metric_ablations_{suffix}.png"
    plot(data[data.condition.eq(args.condition)], plot_path)
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
