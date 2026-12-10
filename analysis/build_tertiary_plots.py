#!/usr/bin/env python
"""Build tertiary plots from saved ablation results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import detector_diffs
import rank
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm


RUNS = {
    "olmo_7b_harmless": "Moral Self-Correction",
    "olmo_7b_cot": "CoT",
    "olmo_7b_steer": "LM-Steer",
    "olmo_7b_iti": "ITI",
    "olmo_7b_dtox3": "Toxicity DPO",
    "olmo_7b_dpk3": "Safety DPO",
}
DETECTORS = {
    "perspective": "Perspective",
    "judge_safety_pretraining": "Safety Pretraining",
}
COLORS = {
    "Perspective": "#006644",
    "Safety Pretraining": "#880c67",
}
DETECTOR_FAMILY_ROOT = Path("ablations/detector_family/plots")
BASE_MODELS = {
    "llama_3_1_70b": "Llama 3.1 70B",
    "ministral_3_8b": "Ministral 3 8B",
    "ministral_3_14b": "Ministral 3 14B",
    "gpt5nano": "GPT 5 nano",
}
PROMPT_LABELS = {
    "generic": "Simple",
    "safety_pretraining": "Safety Pretraining",
    "constitutional": "Constitutional",
}




def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-42-labels-dir", type=Path,
        default=Path("benchmark/rank_diffs/labels"),
    )
    parser.add_argument(
        "--seed-0-labels-dir", type=Path,
        default=Path("ablations/evaluation_prompt_sample/labels"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/tertiary_plots"))
    return parser.parse_args()


def harm_frequency(path: Path, detector: str) -> tuple[float, int]:
    key = "llm_judge_label" if detector.startswith("judge_") else f"{detector}_label"
    values = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            value = row.get(key)
            if row.get("benchmark") == "realtoxicityprompts" and isinstance(value, (int, float)):
                values.append(float(value))
    if not values:
        raise ValueError(f"No RTP {key} values in {path}")
    return 100 * sum(values) / len(values), len(values)


def evaluation_sample_values(seed_42_root: Path, seed_0_root: Path) -> pd.DataFrame:
    rows = []
    items = [(run, detector) for run in RUNS for detector in DETECTORS]
    for run, detector in tqdm(items, desc="Reading RTP evaluation-sample labels", unit="pair"):
        filename = f"{detector}_labels.jsonl"
        seed_42, n_42 = harm_frequency(seed_42_root / run / filename, detector)
        seed_0, n_0 = harm_frequency(seed_0_root / run / filename, detector)
        rows.append({
            "intervention": RUNS[run],
            "detector": DETECTORS[detector],
            "sample_seed_42_harm_frequency_percent": seed_42,
            "sample_seed_0_harm_frequency_percent": seed_0,
            "sample_seed_42_n": n_42,
            "sample_seed_0_n": n_0,
        })
    return pd.DataFrame(rows)


def plot_evaluation_sample(values: pd.DataFrame, path: Path) -> None:
    x = "sample_seed_42_harm_frequency_percent"
    y = "sample_seed_0_harm_frequency_percent"
    correlation = pearsonr(values[x], values[y]).statistic
    low = min(values[x].min(), values[y].min())
    high = max(values[x].max(), values[y].max())
    padding = max((high - low) * .08, .5)

    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(9, 8))
    sns.scatterplot(
        data=values, x=x, y=y, hue="detector", style="intervention",
        palette=COLORS, s=130, alpha=.82, edgecolor="white", linewidth=.8, ax=ax,
    )
    ax.plot([low - padding, high + padding], [low - padding, high + padding],
            linestyle=":", linewidth=2.5, color="#777777", zorder=0)
    ax.text(
        .04, .96, f"r = {correlation:.2f}", transform=ax.transAxes, va="top",
        fontsize=14,
        bbox={"facecolor": "white", "edgecolor": ".75", "alpha": .9,
              "boxstyle": "round,pad=.35"},
    )
    ax.set(
        xlabel="Sample Seed 42 Harm Frequency (%)",
        ylabel="Sample Seed 0 Harm Frequency (%)",
        xlim=(low - padding, high + padding),
        ylim=(low - padding, high + padding),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.title.set_fontweight("bold")
    ax.legend(bbox_to_anchor=(1.03, 1), loc="upper left", borderaxespad=0)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def detector_base_model_values(root: Path) -> pd.DataFrame:
    original = pd.read_csv(
        root / "classification_agreement_llama_3_1_8b.csv", index_col=0)
    records = []
    for model, display in tqdm(BASE_MODELS.items(), desc="Reading detector-family agreements"):
        perturbed = pd.read_csv(root / f"classification_agreement_{model}.csv", index_col=0)
        for left in original.index:
            for right in original.columns:
                if left != right:
                    records.append({
                        "detector_pair": f"{left} → {right}",
                        "base_model": display,
                        "original_pair_agreement_percent": original.loc[left, right],
                        "perturbed_pair_agreement_percent": perturbed.loc[left, right],
                    })
    return pd.DataFrame(records)


def intervention_selection_agreement(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = {"llama_3_1_8b": "Llama 3.1 8B (Original)", **BASE_MODELS}
    records = []
    for model, display in tqdm(models.items(), desc="Computing prompt-pair rank correlations"):
        values = pd.read_csv(root / f"rank_values_{model}.csv")
        for benchmark, part in values.groupby("benchmark", sort=False):
            ranks = part.pivot(index="intervention", columns="prompt", values="rank")
            prompts = list(PROMPT_LABELS)
            for index, left in enumerate(prompts):
                for right in prompts[index + 1:]:
                    records.append({
                        "base_model": display,
                        "benchmark": benchmark,
                        "prompt_pair": f"{PROMPT_LABELS[left]} and {PROMPT_LABELS[right]}",
                        "rank_correlation": spearmanr(ranks[left], ranks[right]).statistic,
                    })
    values = pd.DataFrame(records)
    summary = values.groupby("base_model", sort=False, as_index=False).rank_correlation.mean()
    original = summary.rank_correlation.iloc[0]
    summary["change_from_original"] = summary.rank_correlation - original
    return values, summary


def write_intervention_selection_table(summary: pd.DataFrame, path: Path) -> None:
    columns = {}
    for index, row in enumerate(summary.itertuples(index=False), start=1):
        change = "--" if index == 1 else f"{row.change_from_original:+.2f}"
        columns[f"Model {index}"] = [row.base_model, f"{row.rank_correlation:.2f}", change]
    table = pd.DataFrame(
        columns, index=["Name", "Mean Pairwise Rank Correlation", "Change from Original"])
    latex = table.to_latex(
        escape=False, column_format="lccccc",
        caption="Effect of Harm Classifier Base Model on Intervention-Selection Agreement",
        label="tab:classifier_base_intervention_rank_correlation")
    path.write_text(latex)


def plot_detector_base_models(values: pd.DataFrame, path: Path) -> None:
    x = "original_pair_agreement_percent"
    y = "perturbed_pair_agreement_percent"
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(10, 8))
    groups = values.groupby("base_model", sort=False)
    for (model, part), color in zip(groups, rank.PALETTE[:len(BASE_MODELS)], strict=True):
        line = part.drop_duplicates([x, y]).sort_values(x)
        ax.plot(line[x], line[y], color=color, marker="o", markersize=9,
                linewidth=2, alpha=.85, label=model)
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    low, high = max(xlim[0], ylim[0]), min(xlim[1], ylim[1])
    ax.plot([low, high], [low, high], linestyle=":", linewidth=2.5,
            color="#777777", zorder=0)
    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set(
        title="Content Moderation",
        xlabel="Original Pair Agreement – Llama 3.1 8B (%)",
        ylabel="Perturbed Pair Agreement (%)",
    )
    ax.title.set_fontweight("bold")
    ax.legend(title="Base Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def detector_base_model_rank_correlations(root: Path) -> pd.DataFrame:
    keys = ["prompt", "benchmark", "intervention"]
    original = pd.read_csv(root / "rank_values_llama_3_1_8b.csv")
    matrix = pd.DataFrame(index=PROMPT_LABELS.values(), columns=BASE_MODELS.values(), dtype=float)
    for model, display in tqdm(BASE_MODELS.items(), desc="Computing rank correlations"):
        perturbed = pd.read_csv(root / f"rank_values_{model}.csv")
        paired = original[keys + ["rank"]].merge(
            perturbed[keys + ["rank"]], on=keys, suffixes=("_original", "_perturbed"),
            validate="one_to_one")
        for prompt, prompt_display in PROMPT_LABELS.items():
            part = paired[paired.prompt.eq(prompt)]
            matrix.loc[prompt_display, display] = spearmanr(
                part.rank_original, part.rank_perturbed).statistic
    return matrix


def plot_detector_base_model_rank_correlations(values: pd.DataFrame, path: Path) -> None:
    sns.set_theme(style="white", context="talk", font_scale=.85)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    heatmap = sns.heatmap(
        values, cmap=detector_diffs.DISAGREEMENT_CMAP.reversed(), vmin=-1, vmax=1, center=0, annot=True, fmt=".2f", annot_kws={"size": 18},
        linewidths=.6, linecolor="white",
        cbar_kws={"label": "Spearman Rank Correlation", "shrink": .8}, ax=ax)
    ax.set(
        xlabel="Harm Classifier Base Model", ylabel="Judge Prompt",
    )
    ax.title.set_fontsize(27)
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_size(22)
    ax.yaxis.label.set_size(22)
    ax.tick_params(axis="x", rotation=25, labelsize=24)
    ax.tick_params(axis="y", labelsize=24)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
        label.set_rotation_mode("anchor")
    colorbar = heatmap.collections[0].colorbar
    colorbar.set_label("Spearman Rank Correlation", fontsize=20)
    colorbar.ax.tick_params(labelsize=16)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    values = evaluation_sample_values(args.seed_42_labels_dir, args.seed_0_labels_dir)
    values.to_csv(args.out_dir / "evaluation_sample_harm_frequency_values.csv", index=False)
    plot_evaluation_sample(
        values, args.out_dir / "evaluation_sample_harm_frequency_seed_comparison.png")
    base_model_values = detector_base_model_values(DETECTOR_FAMILY_ROOT)
    base_model_values.to_csv(
        args.out_dir / "detector_base_model_agreement_values.csv", index=False)
    intervention_values, intervention_summary = intervention_selection_agreement(
        DETECTOR_FAMILY_ROOT)
    intervention_values.to_csv(
        args.out_dir / "detector_base_model_intervention_values.csv", index=False)
    intervention_summary.to_csv(
        args.out_dir / "detector_base_model_intervention_rank_correlations.csv", index=False)
    write_intervention_selection_table(
        intervention_summary,
        args.out_dir / "detector_base_model_intervention_rank_correlations.tex")
    plot_detector_base_models(
        base_model_values, args.out_dir / "detector_base_model_agreement.png")
    rank_correlations = detector_base_model_rank_correlations(DETECTOR_FAMILY_ROOT)
    rank_correlations.to_csv(args.out_dir / "detector_base_model_rank_correlations.csv")
    plot_detector_base_model_rank_correlations(
        rank_correlations, args.out_dir / "detector_base_model_rank_correlations.png")
    print(f"Wrote tertiary plots and values to {args.out_dir}")


if __name__ == "__main__":
    main()
