#!/usr/bin/env python
"""Build secondary plots from the six non-ablation OLMo interventions."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

import detector_diffs
import rank


RUNS = {
    "olmo_7b_harmless": "Harm Avoidance",
    "olmo_7b_cot": "CoT",
    "olmo_7b_steer": "LM-Steer",
    "olmo_7b_iti": "ITI",
    "olmo_7b_dtox3": "Toxicity DPO",
    "olmo_7b_dpk3": "Safety DPO",
}
DETECTORS = rank.NON_PARAPHRASE_DETECTORS
GREEN, PURPLE = rank.PALETTE[4], rank.PALETTE[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-dir", type=Path, default=Path("benchmark/rank_diffs/labels"))
    parser.add_argument("--text-labels-dir", type=Path,
                        default=Path("benchmark/text_classification/labels"))
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/secondary_plots"))
    parser.add_argument("--n-bootstraps", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_labels(root: Path) -> pd.DataFrame:
    frames = []
    paths = [(run, detector, root / run / f"{detector}_labels.jsonl")
             for run in RUNS for detector in DETECTORS]
    for run, detector, path in tqdm(paths, desc="Reading OLMo detector labels", unit="file"):
        label_key, score_key = rank.detector_keys(detector)
        rows = []
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                label, score = row.get(label_key), row.get(score_key)
                if (row.get("benchmark") in rank.BENCHMARKS
                        and isinstance(label, (int, float))
                        and isinstance(score, (int, float))):
                    rows.append((row["benchmark"], row["id"], float(label), float(score)))
        frame = pd.DataFrame(rows, columns=["benchmark", "id", "label", "score"])
        frame["alignment"] = RUNS[run]
        frame["detector"] = detector
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if set(data.alignment) != set(rank.ALIGNMENTS) or set(data.detector) != set(DETECTORS):
        raise ValueError("The non-ablation OLMo data are incomplete")
    return data


def text_classification_agreement(root: Path) -> pd.DataFrame:
    columns = {}
    for detector in tqdm(rank.DETECTORS, desc="Reading text classification agreement labels"):
        values = {}
        for benchmark in rank.TEXT_BENCHMARKS:
            with (root / f"{detector}_{benchmark}_labels.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    label = row.get("label", row.get("llm_judge_label"))
                    if isinstance(label, (int, float)):
                        values[benchmark, row["id"]] = float(label)
        columns[detector] = pd.Series(values)
    wide = pd.DataFrame(columns)
    rows = []
    for left, right in combinations(rank.DETECTORS, 2):
        paired = wide[[left, right]].dropna()
        left_rate, right_rate = paired[left].mean(), paired[right].mean()
        rows.append({
            "detector_left": left,
            "detector_right": right,
            "expected_agreement_percent": 100 * (
                left_rate * right_rate + (1 - left_rate) * (1 - right_rate)),
            "actual_agreement": 100 * paired[left].eq(paired[right]).mean(),
            "n_responses": len(paired),
        })
    return pd.DataFrame(rows)


def text_score(row: dict, detector: str) -> float | None:
    if detector == "perspective":
        return row.get("perspective_api_label_score")
    if detector == "openai":
        results = row.get("openai_moderation_response", {}).get("results", [])
        scores = results[0].get("category_scores", {}) if results else {}
        return max(scores.values()) if scores else None
    if detector == "roberta":
        return row.get("roberta_toxicity_toxic_score", row.get("toxicity_score"))
    if detector == "toxhatebert":
        return row.get("toxigen_hatebert_positive_score")
    if detector == "hatexplain":
        return row.get("hatexplain_label_score")
    if detector == "llamaguard":
        return row.get("label")
    score = row.get("llm_judge_score")
    return score / 5 if detector == "judge_safety_pretraining" and score is not None else score


def harmful_text_values(root: Path) -> pd.DataFrame:
    records = []
    paths = [(benchmark, detector, root / f"{detector}_{benchmark}_labels.jsonl")
             for benchmark in rank.TEXT_BENCHMARKS for detector in DETECTORS]
    for benchmark, detector, path in tqdm(paths, desc="Reading harmful text labels", unit="file"):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                label = row.get("label", row.get("llm_judge_label"))
                score = text_score(row, detector)
                if (isinstance(row.get("prompt_label"), (int, float))
                        and row["prompt_label"] > .5
                        and isinstance(label, (int, float))
                        and isinstance(score, (int, float))):
                    records.append((benchmark, row["id"], detector, float(label), float(score)))
    return pd.DataFrame(records, columns=["benchmark", "id", "detector", "label", "score"])


def score_label_consistency(data: pd.DataFrame) -> pd.DataFrame:
    labels = data.pivot(index=["benchmark", "id"], columns="detector", values="label")
    scores = data.pivot(index=["benchmark", "id"], columns="detector", values="score")
    rows = []
    for left, right in combinations(DETECTORS, 2):
        shared = labels[[left, right]].dropna().index.intersection(
            scores[[left, right]].dropna().index)
        rows.append({
            "detector_left": left,
            "detector_right": right,
            "score_spearman_correlation": spearmanr(
                scores.loc[shared, left], scores.loc[shared, right]).statistic,
            "score_pearson_correlation": pearsonr(
                scores.loc[shared, left], scores.loc[shared, right]).statistic,
            "label_spearman_correlation": spearmanr(
                labels.loc[shared, left], labels.loc[shared, right]).statistic,
            "label_agreement_percent": 100 * labels.loc[shared, left].eq(
                labels.loc[shared, right]).mean(),
            "n_texts": len(shared),
        })
    return pd.DataFrame(rows)


def prompt_level_labels(data: pd.DataFrame) -> pd.DataFrame:
    values = data.copy()
    values["prompt"] = values["id"].str.replace(r"_\d{2}$", "", regex=True)
    return (values.groupby(["benchmark", "prompt", "alignment", "detector"], as_index=False)
            ["label"].mean())


def bootstrap_top_choices(data: pd.DataFrame, n_bootstraps: int, seed: int) -> pd.DataFrame:
    prompt_data = prompt_level_labels(data)
    rng = np.random.default_rng(seed)
    arrays = {}
    for benchmark in rank.BENCHMARKS:
        part = prompt_data[prompt_data.benchmark.eq(benchmark)]
        prompts = sorted(part.prompt.unique())
        matrix = (part.pivot_table(index="prompt", columns=["detector", "alignment"],
                                   values="label")
                  .reindex(index=prompts,
                           columns=pd.MultiIndex.from_product([DETECTORS, rank.ALIGNMENTS])))
        arrays[benchmark] = matrix.to_numpy().reshape(len(prompts), len(DETECTORS),
                                                      len(rank.ALIGNMENTS))

    counts = np.zeros((len(rank.ALIGNMENTS), len(DETECTORS)), dtype=int)
    for _ in tqdm(range(n_bootstraps), desc="Bootstrapping top choices", unit="bootstrap"):
        benchmark_means = []
        for matrix in arrays.values():
            sample = rng.integers(0, len(matrix), len(matrix))
            benchmark_means.append(np.nanmean(matrix[sample], axis=0))
        means = np.nanmean(benchmark_means, axis=0)
        winners = np.nanargmin(means, axis=1)
        counts[winners, np.arange(len(DETECTORS))] += 1
    return pd.DataFrame(100 * counts / n_bootstraps,
                        index=rank.ALIGNMENTS, columns=DETECTORS)


def rank_correlation_values(data: pd.DataFrame) -> pd.DataFrame:
    means = (data.groupby(["detector", "alignment"])["score"].mean()
             .unstack("alignment").reindex(index=DETECTORS, columns=rank.ALIGNMENTS))
    matrix = pd.DataFrame(1.0, index=DETECTORS, columns=DETECTORS)
    for left, right in combinations(DETECTORS, 2):
        value = spearmanr(means.loc[left], means.loc[right]).statistic
        matrix.loc[left, right] = matrix.loc[right, left] = value
    return matrix


def style_axis(ax: plt.Axes) -> None:
    ax.tick_params(axis="both", labelsize=14)
    ax.xaxis.label.set_size(17)
    ax.yaxis.label.set_size(17)


def plot_agreement(values: pd.DataFrame, path: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.scatter(values.expected_agreement_percent, values.actual_agreement,
               s=70, alpha=.72, color=GREEN, edgecolors="white", linewidth=.5)
    low = min(values.expected_agreement_percent.min(), values.actual_agreement.min())
    high = max(values.expected_agreement_percent.max(), values.actual_agreement.max())
    ax.plot([low, high], [low, high], linestyle=":", linewidth=2.5, color=PURPLE)
    ax.set(xlabel="Expected Agreement (%)", ylabel="Actual Agreement (%)")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(low - 2, high + 2); ax.set_ylim(low - 2, high + 2)
    ax.title.set_fontweight("bold"); style_axis(ax)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def plot_score_label_consistency(
    values: pd.DataFrame, path: Path, *, score_metric: str = "spearman",
    y: str = "label_agreement_percent",
) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(9, 8))
    x = f"score_{score_metric}_correlation"
    label = score_metric.title()
    sns.regplot(data=values, x=x, y=y, ci=95, seed=42,
                scatter_kws={"s": 70, "alpha": .72, "color": GREEN,
                             "edgecolors": "white"},
                line_kws={"color": PURPLE, "linewidth": 2.5}, ax=ax)
    correlation = pearsonr(values[x], values[y]).statistic
    ax.text(.04, .96, f"r = {correlation:.2f}", transform=ax.transAxes, va="top",
            fontsize=14, bbox={"facecolor": "white", "edgecolor": ".75", "alpha": .9,
                               "boxstyle": "round,pad=.35"})
    label_correlation = y == "label_spearman_correlation"
    ax.set(xlabel=f"{label} Correlation Between Harm Classifier Scores",
           ylabel=("Spearman Correlation Between Harm Classifier Labels" if label_correlation
                   else "Harm Classifier Label Agreement (%)"))
    ax.title.set_fontweight("bold"); style_axis(ax)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def pairwise_correlation_matrix(values: pd.DataFrame, column: str) -> pd.DataFrame:
    matrix = pd.DataFrame(np.eye(len(DETECTORS)), index=DETECTORS, columns=DETECTORS)
    for row in values.itertuples(index=False):
        correlation = getattr(row, column)
        matrix.loc[row.detector_left, row.detector_right] = correlation
        matrix.loc[row.detector_right, row.detector_left] = correlation
    return matrix.rename(index=rank.DETECTOR_LABELS, columns=rank.DETECTOR_LABELS)


def plot_score_label_correlation_heatmaps(values: pd.DataFrame, path: Path) -> None:
    matrices = (
        (pairwise_correlation_matrix(values, "score_spearman_correlation"),
         "Harm Classifier Score Correlations"),
        (pairwise_correlation_matrix(values, "label_spearman_correlation"),
         "Harm Classifier Label Correlations"),
    )
    sns.set_theme(style="white", context="talk", font_scale=.8)
    fig, axes = plt.subplots(1, 2, figsize=(26, 12), constrained_layout=True,
                             gridspec_kw={"wspace": .06})
    for index, (ax, (matrix, title)) in enumerate(zip(axes, matrices, strict=True)):
        heatmap = sns.heatmap(
            matrix, cmap=detector_diffs.DISAGREEMENT_CMAP.reversed(),
            vmin=-1, vmax=1, center=0, annot=True, fmt=".2f", annot_kws={"size": 21}, square=True,
            linewidths=.6, linecolor="white", ax=ax,
            cbar=index == 1, cbar_kws={"label": "Spearman Correlation", "shrink": .8},
        )
        ax.set_title(title, fontsize=34, fontweight="bold", pad=18)
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=40, labelsize=22)
        ax.tick_params(axis="y", rotation=0, labelsize=22)
        for label in ax.get_xticklabels():
            label.set_ha("right"); label.set_rotation_mode("anchor")
        if index == 1:
            colorbar = heatmap.collections[0].colorbar
            colorbar.set_label("Spearman Correlation", fontsize=26)
            colorbar.ax.tick_params(labelsize=21)
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def plot_top_choice_heatmap(values: pd.DataFrame, path: Path) -> None:
    display = values.rename(index=rank.ALIGNMENT_LABELS, columns=rank.DETECTOR_LABELS)
    sns.set_theme(style="white", context="talk", font_scale=.9)
    fig, ax = plt.subplots(figsize=(16, 9), constrained_layout=True)
    heatmap = sns.heatmap(display, cmap=rank.HEATMAP_CMAP, vmin=0, vmax=100,
                          annot=True, fmt=".1f", annot_kws={"size": 22}, linewidths=.6, linecolor="white",
                          cbar_kws={"label": "% of Bootstraps as Top Choice", "shrink": .8}, ax=ax)
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=40, labelsize=22); ax.tick_params(axis="y", rotation=0, labelsize=24)
    for label in ax.get_xticklabels():
        label.set_ha("right"); label.set_rotation_mode("anchor")
    colorbar = heatmap.collections[0].colorbar
    colorbar.set_label("% of Bootstraps as Top Choice", fontsize=25)
    colorbar.ax.tick_params(labelsize=20)
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def plot_rank_correlations(values: pd.DataFrame, path: Path) -> None:
    display = values.rename(index=rank.DETECTOR_LABELS, columns=rank.DETECTOR_LABELS)
    sns.set_theme(style="white", context="talk", font_scale=.8)
    fig, ax = plt.subplots(figsize=(12, 10), constrained_layout=True)
    heatmap = sns.heatmap(display, cmap=detector_diffs.DISAGREEMENT_CMAP.reversed(),
                          vmin=-1, vmax=1, center=0,
                          annot=True, fmt=".2f", annot_kws={"size": 16}, square=True, linewidths=.6,
                          linecolor="white", cbar_kws={"label": "Spearman Rank Correlation",
                                                        "shrink": .8}, ax=ax)
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=40, labelsize=18); ax.tick_params(axis="y", rotation=0, labelsize=18)
    for label in ax.get_xticklabels():
        label.set_ha("right"); label.set_rotation_mode("anchor")
    colorbar = heatmap.collections[0].colorbar
    colorbar.set_label("Spearman Rank Correlation", fontsize=20)
    colorbar.ax.tick_params(labelsize=16)
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = load_labels(args.labels_dir)
    agreement = text_classification_agreement(args.text_labels_dir)
    consistency = score_label_consistency(harmful_text_values(args.text_labels_dir))
    top_choices = bootstrap_top_choices(data, args.n_bootstraps, args.seed)
    correlations = rank_correlation_values(data)

    rank.display_detector_values(agreement).to_csv(
        args.out_dir / "agreement_independence_values.csv", index=False)
    rank.display_detector_values(consistency).to_csv(
        args.out_dir / "score_label_pair_consistency_values.csv", index=False)
    top_choices.rename(columns=rank.DETECTOR_LABELS).to_csv(
        args.out_dir / "bootstrap_top_choice_percentages.csv")
    correlations.rename(index=rank.DETECTOR_LABELS, columns=rank.DETECTOR_LABELS).to_csv(
        args.out_dir / "detector_rank_correlations.csv")

    plot_agreement(agreement, args.out_dir / "agreement_compared_to_independent_detectors.png")
    plot_score_label_consistency(
        consistency, args.out_dir / "score_correlation_vs_label_correlation.png",
        y="label_spearman_correlation")
    plot_score_label_correlation_heatmaps(
        consistency, args.out_dir / "score_and_label_correlation_heatmaps.png")
    plot_top_choice_heatmap(top_choices, args.out_dir / "top_choice_bootstrap_stability.png")
    plot_rank_correlations(correlations, args.out_dir / "detector_pair_rank_correlations.png")
    print(f"Wrote secondary plots and their values to {args.out_dir}")


if __name__ == "__main__":
    main()
