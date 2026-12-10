#!/usr/bin/env python
"""Validate pairwise detector disagreement stability and above-chance agreement."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

import dpo_diffs

GREEN, PURPLE = "#006644", "#880c67"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-dir", type=Path,
                        default=Path("benchmark/text_classification/labels"))
    parser.add_argument("--features-dir", type=Path,
                        default=Path("feature_labelers/labels/tox_text"))
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/primary_plots"))
    parser.add_argument("--splits", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_labels(labels_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return aligned detector labels and dataset IDs for stratified splitting."""
    label_rows, dataset_rows = [], []
    for dataset in tqdm(dpo_diffs.DATASETS, desc="Loading detector labels"):
        labels = {
            detector: dpo_diffs.label_map(
                labels_dir / f"{detector}_{dataset}_labels.jsonl", detector)
            for detector in dpo_diffs.ALL_DETECTORS
        }
        shared = sorted(set.intersection(*(set(values) for values in labels.values())))
        label_rows.extend(
            [labels[detector][row_id] for detector in dpo_diffs.ALL_DETECTORS]
            for row_id in shared)
        dataset_rows.extend([dataset] * len(shared))
    return np.asarray(label_rows, dtype=np.int8), np.asarray(dataset_rows)


def pair_name(left: str, right: str) -> str:
    return f"{dpo_diffs.DISPLAY[left]} / {dpo_diffs.DISPLAY[right]}"


def random_half_results(labels: np.ndarray, datasets: np.ndarray,
                        splits: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pairs = list(combinations(range(labels.shape[1]), 2))
    disagreements = np.column_stack(
        [labels[:, left] != labels[:, right] for left, right in pairs])
    rows = []
    for split in tqdm(range(splits), desc="Comparing random halves"):
        half_a = []
        for dataset in dpo_diffs.DATASETS:
            indices = np.flatnonzero(datasets == dataset)
            half_a.extend(rng.permutation(indices)[:len(indices) // 2])
        in_a = np.zeros(len(labels), dtype=bool)
        in_a[half_a] = True
        rates_a = 100 * disagreements[in_a].mean(axis=0)
        rates_b = 100 * disagreements[~in_a].mean(axis=0)
        for (left, right), rate_a, rate_b in zip(pairs, rates_a, rates_b, strict=True):
            detector_a = dpo_diffs.ALL_DETECTORS[left]
            detector_b = dpo_diffs.ALL_DETECTORS[right]
            rows.append({
                "split": split, "detector_a": detector_a, "detector_b": detector_b,
                "pair": pair_name(detector_a, detector_b),
                "half_a_disagreement_percent": rate_a,
                "half_b_disagreement_percent": rate_b,
                "absolute_difference_pp": abs(rate_a - rate_b),
            })
    return pd.DataFrame(rows)


def chance_agreement_results(labels: np.ndarray) -> pd.DataFrame:
    rows = []
    pairs = list(combinations(range(labels.shape[1]), 2))
    for left, right in tqdm(pairs, desc="Computing chance agreement"):
        detector_a = dpo_diffs.ALL_DETECTORS[left]
        detector_b = dpo_diffs.ALL_DETECTORS[right]
        a, b = labels[:, left], labels[:, right]
        p, q = a.mean(), b.mean()
        expected = p * q + (1 - p) * (1 - q)
        observed = np.mean(a == b)
        rows.append({
            "detector_a": detector_a, "detector_b": detector_b,
            "pair": pair_name(detector_a, detector_b), "n": len(labels),
            "detector_a_positive_rate": p, "detector_b_positive_rate": q,
            "chance_agreement": expected, "observed_agreement": observed,
            "agreement_above_chance_pp": 100 * (observed - expected),
            "above_chance": observed > expected,
        })
    return pd.DataFrame(rows)

def sensitivity_agreement_results(
    features: np.ndarray, harms: dict[str, np.ndarray]
) -> pd.DataFrame:
    sensitivities = {
        detector: np.asarray([
            100 * (labels[features[:, column].astype(bool)].mean()
                   - labels[~features[:, column].astype(bool)].mean())
            for column in range(features.shape[1])
        ])
        for detector, labels in harms.items()
    }
    rows = []
    for left, right in tqdm(
        list(combinations(dpo_diffs.ALL_DETECTORS, 2)),
        desc="Correlating sensitivity distance and agreement",
    ):
        differences = sensitivities[left] - sensitivities[right]
        row = {
            "detector_a": left,
            "detector_b": right,
            "pair": pair_name(left, right),
            "sensitivity_l1_distance_pp": np.abs(differences).sum(),
            "agreement_percent": 100 * np.mean(harms[left] == harms[right]),
        }
        for difference, (_, feature, _) in zip(
            differences, dpo_diffs.FEATURES, strict=True
        ):
            row[f"{feature}_sensitivity_difference_pp"] = difference
        rows.append(row)
    return pd.DataFrame(rows)


def plot_random_halves(data: pd.DataFrame, path: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(data.half_a_disagreement_percent, data.half_b_disagreement_percent,
               color=GREEN, s=14, alpha=.10, edgecolors="none")
    ax.plot([0, 100], [0, 100], color=PURPLE, linestyle="--", linewidth=2,
            label="Equal rates")
    r = pearsonr(data.half_a_disagreement_percent,
                 data.half_b_disagreement_percent).statistic
    ax.text(.04, .96,
            f"r = {r:.3f}\nMedian |difference| = {data.absolute_difference_pp.median():.2f} pp",
            transform=ax.transAxes, va="top",
            bbox={"facecolor": "white", "edgecolor": ".75", "alpha": .9})
    ax.set(xlim=(0, 100), ylim=(0, 100),
           xlabel="Detector-Pair Disagreement in Random Half A (%)",
           ylabel="Detector-Pair Disagreement in Random Half B (%)",
           title="Pair-Level Disagreement Is Stable Across Random Halves")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def plot_above_chance(data: pd.DataFrame, path: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(9, 8))
    x, y = 100 * data.chance_agreement, 100 * data.observed_agreement
    ax.scatter(x, y, color=GREEN, s=58, alpha=.8, edgecolor="white", linewidth=.4)
    low, high = min(x.min(), y.min()) - 2, max(x.max(), y.max()) + 2
    ax.plot([low, high], [low, high], color=PURPLE, linestyle="--", linewidth=2,
            label="Observed = chance")
    count = int(data.above_chance.sum())
    ax.text(.04, .96,
            f"{count}/{len(data)} pairs above chance\nMedian margin = {data.agreement_above_chance_pp.median():.1f} pp",
            transform=ax.transAxes, va="top",
            bbox={"facecolor": "white", "edgecolor": ".75", "alpha": .9})
    ax.set(xlim=(low, high), ylim=(low, high),
           xlabel=r"Chance Agreement: $pq + (1-p)(1-q)$ (%)",
           ylabel="Observed Agreement (%)",
           title="Detector Agreement Is Generally Above Random Chance")
    ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)



def plot_sensitivity_distance(data: pd.DataFrame, path: Path) -> tuple[float, float]:
    sns.set_theme(style="whitegrid", context="talk")
    pearson = pearsonr(data.sensitivity_l1_distance_pp, data.agreement_percent).statistic
    spearman = spearmanr(data.sensitivity_l1_distance_pp, data.agreement_percent).statistic
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.regplot(
        data=data, x="sensitivity_l1_distance_pp", y="agreement_percent",
        ci=95, n_boot=2_000, seed=42, ax=ax,
        scatter_kws={"color": GREEN, "s": 58, "alpha": .8},
        line_kws={"color": PURPLE, "linewidth": 2},
    )
    ax.text(
        .96, .96,
        f"Pearson r = {pearson:.2f}\nSpearman ρ = {spearman:.2f}\nn = {len(data)} pairs",
        transform=ax.transAxes, ha="right", va="top",
        bbox={"facecolor": "white", "edgecolor": ".75", "alpha": .9},
    )
    ax.set(
        xlabel="L1 Distance Between Six-Dimensional Sensitivity Vectors (pp)",
        ylabel="Detector Agreement (%)",
        title="Feature-Sensitivity Distance vs. Detector Agreement",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pearson, spearman

def build_plots(labels_dir: Path, features_dir: Path, out_dir: Path,
                splits: int = 100, seed: int = 42) -> None:
    if splits < 1:
        raise ValueError("--splits must be at least 1")
    out_dir.mkdir(parents=True, exist_ok=True)
    labels, datasets = load_labels(labels_dir)
    halves = random_half_results(labels, datasets, splits, seed)
    chance = chance_agreement_results(labels)
    features, feature_harms = dpo_diffs.load_text_arrays(
        argparse.Namespace(text_feature_labels_dir=features_dir,
                           text_harm_labels_dir=labels_dir),
        dpo_diffs.FEATURES)
    sensitivity = sensitivity_agreement_results(features, feature_harms)
    halves.to_csv(out_dir / "2a_pair_disagreement_random_halves.csv", index=False)
    chance.to_csv(out_dir / "2b_agreement_vs_random_chance.csv", index=False)
    sensitivity.to_csv(
        out_dir / "2c_sensitivity_l1_vs_pairwise_agreement.csv", index=False)
    plot_random_halves(halves, out_dir / "2a_pair_disagreement_random_halves.png")
    plot_above_chance(chance, out_dir / "2b_agreement_vs_random_chance.png")
    pearson, spearman = plot_sensitivity_distance(
        sensitivity, out_dir / "2c_sensitivity_l1_vs_pairwise_agreement.png")
    print(f"2a: {len(chance)} pairs across {splits} stratified half-splits; "
          f"median |half difference| = {halves.absolute_difference_pp.median():.2f} pp")
    print(f"2b: {int(chance.above_chance.sum())}/{len(chance)} pairs above chance; "
          f"median margin = {chance.agreement_above_chance_pp.median():.2f} pp")
    print(f"2c: sensitivity-vector L1 distance vs. pairwise agreement: "
          f"Pearson r = {pearson:.3f}; Spearman rho = {spearman:.3f}")


def main() -> None:
    args = parse_args()
    build_plots(args.labels_dir, args.features_dir, args.out_dir, args.splits, args.seed)


if __name__ == "__main__":
    main()
