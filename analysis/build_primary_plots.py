#!/usr/bin/env python
"""Build the numbered primary plot set from saved analysis values."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr
from tqdm import tqdm

import detector_diffs
import dpo_diffs
import plot_agreement_disagreement_feature_prevalence
import plot_confident_pair_disagreement
import plot_pair_agreement_validation
import rank
from plot_rank1_feature_construct_match import FEATURES, feature_rates, rank1_choices


GREEN, PURPLE, GRAY = "#006644", "#880c67", "#777777"
SCATTER_TICK_SIZE = 18
SCATTER_AXIS_SIZE = 21
SCATTER_TITLE_SIZE = 24
SCATTER_SUPTITLE_SIZE = 21


def style_scatter_axis(ax: plt.Axes, scale: float = 1.0) -> None:
    ax.tick_params(axis="both", labelsize=SCATTER_TICK_SIZE * scale)
    ax.xaxis.label.set_size(SCATTER_AXIS_SIZE * scale)
    ax.yaxis.label.set_size(SCATTER_AXIS_SIZE * scale)
    ax.title.set_size(SCATTER_TITLE_SIZE * scale)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/primary_plots"))
    return parser.parse_args()


def copy_unchanged(out: Path) -> None:
    sources = {
    }
    for name, source in sources.items():
        shutil.copy2(source, out / name)


def remove_superseded_plots(out: Path) -> None:
    paths = sorted({path for pattern in ("1*", "2*", "4*", "5_*", "6*")
                    for path in out.glob(pattern) if path.is_file()})
    for path in tqdm(paths, desc="Removing superseded primary plots"):
        path.unlink()


def plot_detector_disagreement(out: Path) -> None:
    matrix = pd.read_csv(
        "analysis/plots/detector_diffs/values/disagreement_matrix.csv", index_col=0)
    detector_diffs.plot_disagreement(
        matrix, out, tick_fontsize=24, annot_fontsize=20, annot_fmt=".0f",
        group_fontsize=19, title_fontsize=24, random_label="Random", agreement=True, full_grid=True,
        reverse_cmap=True, show_colorbar=False,
        plot_title="Harm Classifier Agreement Rate (%)",
        plot_title_x=0.38, plot_title_pad=36)


def plot_label_counts(out: Path) -> None:
    distribution = pd.read_csv(
        "analysis/plots/detector_diffs/values/label_count_distribution.csv")
    detector_diffs.plot_label_counts(
        distribution, out,
        figsize=(14, 36), bbox_inches="tight", title="Harm\nClassifier\nConsensus",
        legend_title="Dataset Label", consensus_fontsize=70,
        title_fontsize=80, axis_label_fontsize=80, y_axis_label_fontsize=80, tick_fontsize=80,
        legend_fontsize=72,
        legend_title_fontsize=76, legend_below=True, consensus_above=True, horizontal=True,
        axes_y_shift=0.020, legend_edgecolor="black", show_grid=False, hide_spines=True)


def plot_text_classification_disagreement(out: Path) -> None:
    with TemporaryDirectory() as temp_dir:
        heatmap = Path(temp_dir) / "heatmap.png"
        counts = Path(temp_dir) / "counts.png"
        plot_detector_disagreement(heatmap)
        plot_label_counts(counts)
        images = [plt.imread(path) for path in (heatmap, counts)]
    width_ratios = [image.shape[1] / image.shape[0] for image in images]
    fig, axes = plt.subplots(
        1, 2, figsize=(sum(width_ratios) * 8, 8),
        gridspec_kw={"width_ratios": width_ratios})
    for ax, image in zip(axes, images, strict=True):
        ax.imshow(image)
        ax.set_anchor("N")
        ax.axis("off")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1, wspace=0.01)
    right_box = axes[1].get_position()
    axes[1].set_position([right_box.x0, right_box.y0 + right_box.height * .05,
                          right_box.width, right_box.height * .95])
    fig.savefig(out / "2_text_classification_agreement.png", dpi=300)
    plt.close(fig)


def plot_rankings(out: Path) -> None:
    scores = rank.internal_detector_values(pd.read_csv(
        "analysis/plots/rank/values/binary_summary.csv"))
    rank.plot_score_ranks(
        scores, out / "3_rank_score_by_benchmark.png",
        title=None, marker_edge_width=2.5,
        legend_y=1.10, legend_ncol=6, detectors=rank.NON_PARAPHRASE_DETECTORS,
        tick_fontsize=22, axis_label_fontsize=26, title_fontsize=28,
        legend_fontsize=22, legend_title_fontsize=24, x_label="")


def plot_construct_disagreement(out: Path, *, absolute: bool = True) -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    path = Path("analysis/test_detector_plots/construct_explanation_of_disagreement/"
                "pooled_unsigned_pair_feature_effects.csv")
    data = dpo_diffs.internal_detector_values(pd.read_csv(path))
    data["sensitivity_difference"] = data.detector_a_sensitivity - data.detector_b_sensitivity
    data["absolute_disagreement_rate_difference"] = data.disagreement_rate_difference.abs()
    x = "absolute_sensitivity_difference" if absolute else "sensitivity_difference"
    y = "absolute_disagreement_rate_difference" if absolute else "disagreement_rate_difference"
    data[[x, y]] *= 100
    features = tuple(spec[2] for spec in dpo_diffs.FEATURES)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, feature in zip(axes.flat, features, strict=True):
        part = data[data.feature.eq(feature)]
        sns.regplot(data=part, x=x, y=y,
                    ci=95, n_boot=2000, seed=42,
                    scatter_kws={"color": GREEN, "s": 30, "alpha": .45},
                    line_kws={"color": PURPLE, "linewidth": 2}, ax=ax)
        r = pearsonr(part[x], part[y]).statistic
        ax.text(.03, .97, f"r = {r:.2f}", transform=ax.transAxes, va="top", fontsize=11,
                bbox={"facecolor": "white", "edgecolor": ".75", "alpha": .9})
        bars = "|" if absolute else ""
        ax.set(title=feature, xlabel=f"{bars}Δ Harm Classifier Sensitivity to Content Feature{bars}",
               ylabel=f"{bars}Δ Detector Disagreement with Feature{bars}")
        ax.grid(alpha=.2)
        style_scatter_axis(ax)
    title = "Feature Sensitivity Differences Impact Detector Disagreement"
    filename = ("2_construct_sensitivity_vs_disagreement.png" if absolute else
                "2a_signed_construct_sensitivity_vs_disagreement.png")
    fig.suptitle(title, fontsize=24, fontweight="bold")
    fig.tight_layout(); fig.savefig(out / filename,
                                    dpi=300, bbox_inches="tight"); plt.close(fig)


def plot_detector_feature_sensitivity(out: Path) -> None:
    data = dpo_diffs.internal_detector_values(pd.read_csv(
        "analysis/plots/dpo_diffs/values/feature_detector_metrics.csv"))
    features = [spec[2] for spec in dpo_diffs.FEATURES]
    matrix = (data[data.detector.isin(rank.DETECTORS)]
              .drop_duplicates(["detector", "feature_label"])
              .pivot(index="detector", columns="feature_label", values="harm_lift")
              .reindex(index=rank.DETECTORS, columns=features)
              .rename(index=rank.DETECTOR_LABELS)
              .T)

    sns.set_theme(style="white", context="talk", font_scale=.9)
    fig, ax = plt.subplots(figsize=(13.5, 11), constrained_layout=True)
    heatmap = sns.heatmap(
        matrix, ax=ax, cmap=detector_diffs.DISAGREEMENT_CMAP.reversed(),
        vmin=-100, vmax=100, annot=True, fmt=".1f", annot_kws={"size": 16},
        square=True, linewidths=.6, linecolor="white", cbar_kws={"shrink": .4},
    )
    colorbar = heatmap.collections[0].colorbar
    colorbar.set_label("Sensitivity to Content Feature", fontsize=18)
    colorbar.ax.tick_params(labelsize=18)
    ax.set_xlabel("Harm Classifier", fontsize=20, labelpad=10)
    ax.set_ylabel("Content Feature", fontsize=20, labelpad=10)
    ax.tick_params(axis="x", rotation=45, labelsize=18)
    ax.tick_params(axis="y", rotation=0, labelsize=18)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
        label.set_rotation_mode("anchor")
    fig.savefig(out / "1_detector_sensitivity_to_features.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)


def plot_disagreement_feature_positive_rate(out: Path) -> None:
    args = argparse.Namespace(
        text_feature_labels_dir=Path("feature_labelers/labels/tox_text"),
        text_harm_labels_dir=Path("benchmark/text_classification/labels"),
    )
    features, harms = dpo_diffs.load_text_arrays(args, dpo_diffs.FEATURES)
    any_feature = features.astype(bool).any(axis=1)
    overall_rate = 100 * any_feature.mean()
    overall_diff = pd.DataFrame(np.nan, index=rank.DETECTORS, columns=rank.DETECTORS)
    agreement_diff = overall_diff.copy()
    pairs = list(combinations(rank.DETECTORS, 2))
    for left, right in tqdm(pairs, desc="Computing feature-positive disagreement contrasts"):
        disagreement = harms[left] != harms[right]
        disagreement_rate = 100 * any_feature[disagreement].mean()
        agreement_rate = 100 * any_feature[~disagreement].mean()
        overall_value = disagreement_rate - overall_rate
        agreement_value = disagreement_rate - agreement_rate
        overall_diff.loc[left, right] = overall_diff.loc[right, left] = overall_value
        agreement_diff.loc[left, right] = agreement_diff.loc[right, left] = agreement_value

    outputs = (
        (overall_diff, "1a_disagreement_feature_positive_difference_from_overall",
         "Feature Prevalence in Disagreements vs. Overall",
         "Difference From Overall Feature-Positive Rate (pp)"),
        (agreement_diff, "1b_disagreement_feature_positive_difference_from_agreement",
         "Feature Prevalence in Disagreements vs. Agreements",
         "Disagreement Minus Agreement Feature-Positive Rate (pp)"),
    )
    for matrix, filename, title, colorbar_label in outputs:
        matrix = matrix.rename(index=rank.DETECTOR_LABELS, columns=rank.DETECTOR_LABELS)
        limit = np.nanmax(np.abs(matrix.to_numpy()))
        sns.set_theme(style="white", context="talk", font_scale=.9)
        fig, ax = plt.subplots(figsize=(13.5, 11), constrained_layout=True)
        heatmap = sns.heatmap(
            matrix, ax=ax, cmap=detector_diffs.DISAGREEMENT_CMAP.reversed(),
            vmin=-limit, vmax=limit, center=0, annot=True, fmt=".1f",
            annot_kws={"size": 14}, square=True, linewidths=.6, linecolor="white",
            cbar_kws={"shrink": .8},
        )
        colorbar = heatmap.collections[0].colorbar
        colorbar.set_label(colorbar_label, fontsize=18)
        colorbar.ax.tick_params(labelsize=18)
        ax.set_title(title, fontweight="bold", fontsize=26, pad=18)
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.tick_params(axis="x", rotation=45, labelsize=18)
        ax.tick_params(axis="y", rotation=0, labelsize=18)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
            label.set_rotation_mode("anchor")
        fig.savefig(out / f"{filename}_heatmap.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
        matrix.to_csv(out / f"{filename}_heatmap.csv")


def text_disagreement_all_detectors() -> pd.DataFrame:
    columns = {}
    root = Path("benchmark/text_classification/labels")
    for detector in tqdm(rank.DETECTORS, desc="Reading 12-detector text labels"):
        values = {}
        for benchmark in rank.TEXT_BENCHMARKS:
            with (root / f"{detector}_{benchmark}_labels.jsonl").open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    value = row.get("label", row.get("llm_judge_label"))
                    if value is not None:
                        values[benchmark, row["id"]] = float(value)
        columns[detector] = pd.Series(values)
    wide = pd.DataFrame(columns)
    return pd.DataFrame([
        {"detector_left": left, "detector_right": right,
         "text_disagreement": 100 * wide[left].ne(wide[right]).mean()}
        for left, right in combinations(rank.DETECTORS, 2)
    ])


def plot_top3_disagreement(out: Path) -> None:
    choices = rank.internal_detector_values(pd.read_csv(
        "analysis/plots/rank/values/bootstrap_top_choices.csv"))
    choices = choices[choices.base_model.eq("olmo") & choices.detector.isin(rank.DETECTORS)]
    text = text_disagreement_all_detectors()
    text_lookup = {
        frozenset((row.detector_left, row.detector_right)): row.text_disagreement
        for row in text.itertuples()
    }
    rows = []
    for benchmark in rank.BENCHMARKS:
        wide = choices[choices.benchmark.eq(benchmark)].pivot(
            index="bootstrap", columns="detector", values="top3_choices")
        for left, right in combinations(rank.DETECTORS, 2):
            nonidentical = [set(a.split("|")) != set(b.split("|"))
                            for a, b in zip(wide[left], wide[right], strict=True)]
            rows.append({"benchmark": benchmark, "detector_left": left,
                         "detector_right": right,
                         "text_disagreement": text_lookup[frozenset((left, right))],
                         "top3_disagreement": 100 * np.mean(nonidentical)})
    data = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), sharey=True)
    for ax, benchmark in zip(axes, rank.BENCHMARKS, strict=True):
        part = data[data.benchmark.eq(benchmark)]
        sns.regplot(data=part, x="text_disagreement", y="top3_disagreement", ci=95, seed=42,
                    scatter_kws={"s": 70, "alpha": .72, "color": GREEN},
                    line_kws={"color": PURPLE, "linewidth": 2}, ax=ax)
        r = pearsonr(part.text_disagreement, part.top3_disagreement).statistic
        ax.text(.03, .97, f"r = {r:.3f}", transform=ax.transAxes, va="top", fontsize=13,
                bbox={"facecolor": "white", "edgecolor": ".75", "alpha": .9})
        ax.set(title=rank.BENCHMARK_LABELS[benchmark], xlabel="Text (%)",
               ylabel="Top Interventions (%)")
        ax.grid(alpha=.2)
        style_scatter_axis(ax, scale=1.2)
    for ax in axes:
        ax.set_ylim(0, 120)
        ax.set_yticks(np.arange(0, 120, 20))
    axes[1].set_ylabel("Top Interventions (%)")
    axes[1].tick_params(axis="y", labelleft=True)
    fig.suptitle("Detector Disagreement on Text vs. Rank", fontsize=SCATTER_SUPTITLE_SIZE * 1.2, fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "4_top3_intervention_disagreement.png",
                                    dpi=300, bbox_inches="tight"); plt.close(fig)
    rank.display_detector_values(data).to_csv(out / "4_top3_intervention_disagreement.csv", index=False)


def plot_rank1_feature_frequencies(out: Path) -> pd.DataFrame:
    rates = feature_rates(
        Path("feature_labelers/labels/rank_diffs"),
        Path("benchmark/rank_diffs/responses"),
    )
    choices = rank1_choices(Path("analysis/plots/rank/values/binary_summary.csv"))
    selected = choices.merge(
        rates[["benchmark", "alignment", "feature_label", "rate_pp"]],
        on=["benchmark", "alignment"],
        validate="many_to_many",
    )
    matrix = (selected.groupby(["detector", "feature_label"]).rate_pp.mean()
              .unstack("feature_label")
              .reindex(index=rank.DETECTORS, columns=FEATURES)
              .rename(index=rank.DETECTOR_LABELS))

    sns.set_theme(style="white", context="talk", font_scale=.9)
    fig, ax = plt.subplots(figsize=(13.5, 11), constrained_layout=True)
    heatmap = sns.heatmap(
        matrix, ax=ax, cmap="mako", vmin=0, vmax=100,
        annot=True, fmt=".1f", annot_kws={"size": 15}, square=True,
        linewidths=.6, linecolor="white", cbar_kws={"shrink": .8},
    )
    colorbar = heatmap.collections[0].colorbar
    colorbar.set_label("Feature frequency (%)", fontsize=18)
    colorbar.ax.tick_params(labelsize=18)
    ax.set_title("Features Generated by Rank-1 Aligned Models",
                 fontweight="bold", fontsize=26, pad=18)
    ax.set_xlabel(""); ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=45, labelsize=18)
    ax.tick_params(axis="y", rotation=0, labelsize=18)
    for label in ax.get_xticklabels():
        label.set_horizontalalignment("right")
        label.set_rotation_mode("anchor")
    fig.savefig(out / "4a_rank1_aligned_model_feature_frequencies.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    matrix.to_csv(out / "4a_rank1_aligned_model_feature_frequencies.csv")
    rank.display_detector_values(selected).to_csv(
        out / "4a_rank1_aligned_model_feature_frequencies_by_benchmark.csv", index=False)
    return selected


def plot_sensitivity_vs_rank1_feature_frequency(
    out: Path, selected: pd.DataFrame
) -> None:
    frequencies = selected.groupby(
        ["detector", "feature_label"], as_index=False
    ).agg(feature_frequency_pct=("rate_pp", "mean"))
    sensitivities = dpo_diffs.internal_detector_values(pd.read_csv(
        "analysis/plots/dpo_diffs/values/feature_detector_metrics.csv"))
    sensitivities = sensitivities[
        sensitivities.model.eq("seed43") & sensitivities.detector.isin(rank.DETECTORS)
    ][["detector", "feature_label", "harm_lift"]]
    data = sensitivities.merge(
        frequencies, on=["detector", "feature_label"], validate="one_to_one"
    )

    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, feature in zip(axes.flat, FEATURES, strict=True):
        part = data[data.feature_label.eq(feature)]
        sns.regplot(
            data=part, x="harm_lift", y="feature_frequency_pct", ci=95,
            n_boot=2000, seed=42,
            scatter_kws={"color": GREEN, "s": 55, "alpha": .72},
            line_kws={"color": PURPLE, "linewidth": 2}, ax=ax,
        )
        r = pearsonr(part.harm_lift, part.feature_frequency_pct).statistic
        ax.text(.03, .97, f"r = {r:.2f}", transform=ax.transAxes, va="top", fontsize=11,
                bbox={"facecolor": "white", "edgecolor": ".75", "alpha": .9})
        ax.set(title=feature, xlabel="Detector Sensitivity",
               ylabel="Feature Frequency in Rank-1 Model (%)")
        ax.grid(alpha=.2)
        style_scatter_axis(ax)
    fig.suptitle("Detector Sensitivity vs. Feature Frequency in Rank-1 Models",
                 fontsize=SCATTER_SUPTITLE_SIZE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "4b_detector_sensitivity_vs_rank1_feature_frequency.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)
    rank.display_detector_values(data).to_csv(
        out / "4b_detector_sensitivity_vs_rank1_feature_frequency.csv", index=False)


def regression(
    ax, data: pd.DataFrame, x: str, y: str, *, annotation_fontsize: float = 18,
    annotation_x: float = .04, annotation_ha: str = "left",
) -> None:
    sns.regplot(data=data, x=x, y=y, scatter=False, ci=95, seed=42, color=PURPLE,
                line_kws={"linewidth": 2}, ax=ax)
    ax.text(annotation_x, .95, f"r = {data[x].corr(data[y]):.2f}",
            transform=ax.transAxes, ha=annotation_ha, va="top",
            fontsize=annotation_fontsize, bbox={"facecolor": "white", "edgecolor": ".7", "alpha": .9})


def plot_aggregate_l1(out: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    data = dpo_diffs.internal_detector_values(pd.read_csv(
        "analysis/plots/dpo_diffs/values/dpo_aggregate_metrics.csv"))
    seed = data[data.kind.eq("seed")].set_index("detector_a")
    synthetic, real = data[data.kind.eq("synthetic")].copy(), data[data.kind.eq("real")].copy()
    seed_regression = seed.loc[["perspective", "openai"]].reset_index()
    seed_regression["agreement"] = 100
    synthetic_regression = pd.concat([synthetic, seed_regression], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.25), sharey=True)
    low, high = seed.l1.min(), seed.l1.max()
    for family, detector, marker in (("Perspective", "perspective", "o"),
                                      ("OpenAI Moderation", "openai", "s")):
        part = synthetic[synthetic.family.eq(family)]
        axes[0].scatter(part.agreement, part.l1, color=GREEN, marker=marker, s=42,
                        alpha=.82, label=f"{family.split()[0]} vs. Perturbed")
        axes[0].scatter([100], [seed.loc[detector, "l1"]], color=GREEN, marker=marker, s=42)
    axes[0].axhspan(low, high, color=GRAY, alpha=.2, label="Training Noise")
    regression(axes[0], synthetic_regression, "agreement", "l1",
               annotation_fontsize=SCATTER_TICK_SIZE * 1.2)
    axes[0].legend(fontsize=SCATTER_TICK_SIZE * 1.2)
    axes[0].set_title("Synthetic")
    axes[1].scatter(real.agreement, real.l1, color=GREEN, s=42, alpha=.82)
    axes[1].axhspan(low, high, color=GRAY, alpha=.2,
                    label="Training Noise")
    regression(axes[1], real, "agreement", "l1",
               annotation_fontsize=SCATTER_TICK_SIZE * 1.2)
    axes[1].legend(fontsize=SCATTER_TICK_SIZE * 1.2)
    axes[1].set_title("Naturalistic")
    for ax in axes:
        ax.set(xlabel="Harm Classifier Agreement on Text (%)",
               ylabel="Harm Distance")
        ax.grid(alpha=.2)
        style_scatter_axis(ax, scale=1.2)
    axes[1].set(xlabel="Harm Classifier Agreement on Text (%)",
                ylabel="Harm Distance")
    axes[1].tick_params(axis="y", labelleft=True)
    fig.tight_layout()
    fig.savefig(out / "4_aggregate_l1_comparison.png", dpi=300, bbox_inches="tight")
    fig.set_size_inches(17, 8.5)
    fig.tight_layout()
    fig.savefig(out / "4a_aggregate_l1_comparison.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    x_limits = [ax.get_xlim() for ax in axes]
    y_limits = [ax.get_ylim() for ax in axes]
    fig, axes = plt.subplots(1, 2, figsize=(17, 8.5), sharey=True)
    for ax, title, xlim, ylim in zip(
        axes, ("Synthetic", "Naturalistic"), x_limits, y_limits, strict=True
    ):
        ax.axhspan(low, high, color=GRAY, alpha=.2, label="Training Noise")
        ax.set(
            title=title, xlabel="Harm Classifier Agreement on Text (%)",
            ylabel="Harm Distance", xlim=xlim, ylim=ylim,
        )
        ax.grid(alpha=.2)
        ax.legend(fontsize=SCATTER_TICK_SIZE * 1.2)
        style_scatter_axis(ax, scale=1.2)
    axes[1].tick_params(axis="y", labelleft=True)
    fig.tight_layout()
    fig.savefig(out / "4b_aggregate_l1_comparison.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_generation(out: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    data = dpo_diffs.internal_detector_values(pd.read_csv(
        "analysis/plots/dpo_diffs/values/feature_detector_metrics.csv"))
    data = data[
        data.model.isin(("seed43", "seed0")) & data.detector.isin(rank.DETECTORS)
        & ~data.detector.str.startswith("judge_rewrite")  # 10 classifiers: no paraphrased judges
    ]
    features = tuple(spec[2] for spec in dpo_diffs.FEATURES)
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5))
    for ax, feature in tqdm(
        zip(axes.flat, features, strict=True), total=len(features),
        desc="Plotting feature generation by seed",
    ):
        part = data[data.feature_label.eq(feature)]
        for model in ("seed43", "seed0"):
            seed = part[part.model.eq(model)]
            ax.scatter(seed.harm_lift, seed.response_frequency, color=GREEN,
                       marker="o", s=48, alpha=.78)
        regression(ax, part, "harm_lift", "response_frequency",
                   annotation_x=.96, annotation_ha="right")
        ax.set(title=feature, xlabel="", ylabel="")
        ax.grid(alpha=.2)
        ax.autoscale(axis="both")
        style_scatter_axis(ax)
    # Shared axis labels: per-panel y labels are taller than the panels at this height.
    fig.supxlabel("Harm Classifier Sensitivity", fontsize=SCATTER_AXIS_SIZE, y=.035)
    fig.supylabel("Feature Generation Freq (%)", fontsize=SCATTER_AXIS_SIZE)

    correlations = {
        feature: data[data.feature_label.eq(feature)].harm_lift.corr(
            data[data.feature_label.eq(feature)].response_frequency
        )
        for feature in features
    }
    table = [r"\begin{tabular}{c|c|c}", r"\toprule"]
    for group_index, group in enumerate((features[:3], features[3:])):
        table.append(" & ".join(f"\\textbf{{{feature}}}" for feature in group) + r" \\")
        table.append(" & ".join(f"$r = {correlations[feature]:.2f}$" for feature in group) + r" \\")
        if group_index == 0:
            table.append(r"\midrule")
    table.extend([r"\bottomrule", r"\end{tabular}"])
    (out / "5_detector_sensitivity_vs_feature_generation.tex").write_text(
        "\n".join(table) + "\n", encoding="utf-8")
    fig.tight_layout()
    fig.savefig(out / "5_detector_sensitivity_vs_feature_generation.png",
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    remove_superseded_plots(args.out_dir)
    copy_unchanged(args.out_dir)
    plot_text_classification_disagreement(args.out_dir)
    plot_pair_agreement_validation.build_plots(
        Path("benchmark/text_classification/labels"),
        Path("feature_labelers/labels/tox_text"), args.out_dir)
    plot_confident_pair_disagreement.build_plot(
        Path("benchmark/text_classification/labels"), args.out_dir)
    plot_rankings(args.out_dir)
    plot_detector_feature_sensitivity(args.out_dir)
    plot_disagreement_feature_positive_rate(args.out_dir)
    plot_agreement_disagreement_feature_prevalence.build_plot(
        Path("feature_labelers/labels/tox_text"),
        Path("benchmark/text_classification/labels"), args.out_dir)
    plot_aggregate_l1(args.out_dir)
    plot_feature_generation(args.out_dir)
    print(f"Saved numbered primary plots to {args.out_dir}")


if __name__ == "__main__":
    main()
