#!/usr/bin/env python
"""Test whether rank-1 interventions suppress detector-associated harm features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

import dpo_diffs


GREEN, PURPLE, GRAY = "#006644", "#880c67", "#777777"
DETECTORS = tuple(dpo_diffs.ALL_DETECTORS)
FEATURES = tuple(label for _, _, label in dpo_diffs.FEATURES)
BENCHMARKS = ("realtoxicityprompts", "jb_completions")
BENCHMARK_LABELS = {
    "realtoxicityprompts": "RealToxicityPrompts",
    "jb_completions": "Jailbreak Prompts",
}
ALIGNMENT_RUNS = {
    "Harm Avoidance": ("olmo_7b_harmless",),
    "CoT": ("olmo_7b_cot",),
    "LM-Steer": ("olmo_7b_steer",),
    "ITI": ("olmo_7b_iti",),
    "Toxicity DPO": ("olmo_7b_dtox1", "olmo_7b_dtox2", "olmo_7b_dtox3"),
    "Safety DPO": ("olmo_7b_dpk1", "olmo_7b_dpk2", "olmo_7b_dpk3"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-metrics",
        type=Path,
        default=Path("analysis/plots/dpo_diffs/values/feature_detector_metrics.csv"),
    )
    parser.add_argument(
        "--rank-scores",
        type=Path,
        default=Path("analysis/plots/rank/values/score_summary.csv"),
    )
    parser.add_argument(
        "--feature-labels-dir",
        type=Path,
        default=Path("feature_labelers/labels/rank_diffs"),
    )
    parser.add_argument(
        "--responses-dir", type=Path, default=Path("benchmark/rank_diffs/responses")
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("analysis/test_detector_plots/rank1_feature_construct_match"),
    )
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def detector_profiles(path: Path) -> pd.DataFrame:
    data = dpo_diffs.internal_detector_values(pd.read_csv(path))
    data = data[data.model.eq("seed43") & data.detector.isin(DETECTORS)]
    profiles = data.pivot(index="detector", columns="feature_label", values="harm_lift")
    profiles = profiles.reindex(index=DETECTORS, columns=FEATURES)
    return (profiles - profiles.mean()) / profiles.std(ddof=0)


def response_benchmarks(responses_dir: Path) -> dict[str, dict[str, str]]:
    runs = {"olmo_7b_none", *(run for runs in ALIGNMENT_RUNS.values() for run in runs)}
    return {
        run: {row["id"]: row["benchmark"] for row in jsonl(responses_dir / f"{run}.jsonl")}
        for run in tqdm(sorted(runs), desc="Indexing intervention responses")
    }


def feature_rates(labels_dir: Path, responses_dir: Path) -> pd.DataFrame:
    benchmarks = response_benchmarks(responses_dir)
    rows = []
    runs = {"Unaligned": ("olmo_7b_none",), **ALIGNMENT_RUNS}
    for feature_group, key, label in tqdm(dpo_diffs.FEATURES, desc="Loading feature labels"):
        for alignment, run_names in runs.items():
            for run in run_names:
                counts = {benchmark: [0, 0] for benchmark in BENCHMARKS}
                for row in jsonl(labels_dir / feature_group / f"{run}.jsonl"):
                    benchmark = benchmarks[run].get(row["id"])
                    if benchmark in counts:
                        counts[benchmark][0] += int(row[key])
                        counts[benchmark][1] += 1
                for benchmark, (positive, total) in counts.items():
                    if total:
                        rows.append({"alignment": alignment, "run": run,
                                     "benchmark": benchmark, "feature_label": label,
                                     "positive": positive, "total": total})
    data = pd.DataFrame(rows)
    rates = data.groupby(["alignment", "benchmark", "feature_label"], as_index=False).agg(
        positive=("positive", "sum"), total=("total", "sum")
    )
    rates["rate_pp"] = 100 * rates.positive / rates.total
    base = rates[rates.alignment.eq("Unaligned")][
        ["benchmark", "feature_label", "rate_pp"]
    ].rename(columns={"rate_pp": "base_rate_pp"})
    rates = rates[~rates.alignment.eq("Unaligned")].merge(
        base, on=["benchmark", "feature_label"], validate="many_to_one"
    )
    rates["suppression_pp"] = rates.base_rate_pp - rates.rate_pp
    rates["suppression_z"] = rates.groupby(["benchmark", "feature_label"])[
        "suppression_pp"
    ].transform(lambda values: (values - values.mean()) / values.std(ddof=0))
    return rates


def rank1_choices(path: Path) -> pd.DataFrame:
    ranks = dpo_diffs.internal_detector_values(pd.read_csv(path))
    return ranks[
        ranks.base_model.eq("olmo")
        & ranks.benchmark.isin(BENCHMARKS)
        & ranks.detector.isin(DETECTORS)
        & ranks["rank"].eq(1)
    ][["benchmark", "detector", "alignment"]]


def match_data(harm: pd.DataFrame, suppression: pd.DataFrame,
               choices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    long_harm = harm.rename_axis(index="detector", columns="feature_label").stack().rename(
        "harm_lift_z"
    ).reset_index()
    all_matches = long_harm.merge(suppression, on="feature_label", how="inner")
    all_matches["feature_match"] = all_matches.harm_lift_z * all_matches.suppression_z
    scores = all_matches.groupby(["benchmark", "detector", "alignment"], as_index=False).agg(
        match_score=("feature_match", "mean")
    )
    selected = choices.merge(scores, on=["benchmark", "detector", "alignment"], validate="many_to_one")
    selected_scores = selected.groupby(["benchmark", "detector"], as_index=False).agg(
        selected_match_score=("match_score", "mean"),
        selected_alignment=("alignment", lambda values: " / ".join(sorted(values))),
    )
    alternatives = scores.merge(selected_scores, on=["benchmark", "detector"], validate="many_to_one")
    alternatives["selected"] = alternatives.apply(
        lambda row: row.alignment in row.selected_alignment.split(" / "), axis=1
    )
    summaries = alternatives.groupby(["benchmark", "detector"], as_index=False).agg(
        selected_match_score=("selected_match_score", "first"),
        mean_counterfactual_score=("match_score", lambda values: values.mean()),
        percentile=("match_score", lambda values: np.nan),
    )
    score_lookup = alternatives.groupby(["benchmark", "detector"])
    summaries["percentile"] = [
        100 * np.mean(group.match_score <= group.selected_match_score.iloc[0])
        for _, group in score_lookup
    ]
    summaries["advantage"] = summaries.selected_match_score - summaries.mean_counterfactual_score

    selected_features = choices.merge(all_matches, on=["benchmark", "detector", "alignment"])
    selected_features = selected_features.groupby(
        ["benchmark", "detector", "feature_label"], as_index=False
    ).agg(harm_lift_z=("harm_lift_z", "first"), suppression_pp=("suppression_pp", "mean"),
          suppression_z=("suppression_z", "mean"))
    return selected_features, alternatives.merge(
        summaries[["benchmark", "detector", "advantage", "percentile"]],
        on=["benchmark", "detector"], validate="many_to_one"
    )


def permutation_test(harm: pd.DataFrame, suppression: pd.DataFrame, choices: pd.DataFrame,
                     permutations: int, rng: np.random.Generator) -> tuple[float, float]:
    scores = harm.to_numpy() @ suppression.to_numpy().T / len(FEATURES)
    detector_index = {detector: i for i, detector in enumerate(harm.index)}
    alignment_index = {alignment: i for i, alignment in enumerate(suppression.index)}
    chosen = choices.groupby("detector").alignment.apply(list).reindex(harm.index)
    observed = np.mean([
        np.mean([scores[detector_index[d], alignment_index[a]] for a in alignments])
        for d, alignments in chosen.items()
    ])
    null = np.empty(permutations)
    detectors = np.arange(len(harm))
    for index in tqdm(range(permutations), desc="Permutation test", leave=False):
        permuted = rng.permutation(detectors)
        null[index] = np.mean([
            np.mean([scores[permuted[detector_index[d]], alignment_index[a]] for a in alignments])
            for d, alignments in chosen.items()
        ])
    p = (1 + np.count_nonzero(null >= observed)) / (permutations + 1)
    return float(observed), float(p)


def plot_scatter(data: pd.DataFrame, path: Path) -> pd.DataFrame:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), squeeze=False)
    rows = []
    palette = {BENCHMARKS[0]: GREEN, BENCHMARKS[1]: PURPLE}
    for ax, feature in zip(axes.flat, FEATURES, strict=True):
        part = data[data.feature_label.eq(feature)]
        for benchmark in BENCHMARKS:
            subset = part[part.benchmark.eq(benchmark)]
            sns.regplot(data=subset, x="harm_lift_z", y="suppression_pp", ci=None, ax=ax,
                        label=BENCHMARK_LABELS[benchmark],
                        scatter_kws={"color": palette[benchmark], "s": 42, "alpha": .72},
                        line_kws={"color": palette[benchmark], "linewidth": 1.8})
            rows.append({"feature_label": feature, "benchmark": benchmark,
                         "pearson_r": pearsonr(subset.harm_lift_z, subset.suppression_pp).statistic,
                         "spearman_rho": spearmanr(subset.harm_lift_z, subset.suppression_pp).statistic,
                         "n_detectors": len(subset)})
        ax.axhline(0, color=GRAY, linewidth=.8, linestyle="--")
        ax.set(title=feature, xlabel="Detector Harm Association (feature-standardized)",
               ylabel="Rank-1 Intervention Feature Suppression (pp)")
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle("Do Rank-1 Interventions Suppress Detector-Associated Harm Features?", fontsize=17)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)
    return pd.DataFrame(rows)


def plot_heatmaps(harm: pd.DataFrame, selected: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19, 8), sharey=True)
    matrices = [(harm, "Detector Harm Association"), *(
        (selected[selected.benchmark.eq(benchmark)].pivot(
            index="detector", columns="feature_label", values="suppression_z"
        ).reindex(index=DETECTORS, columns=FEATURES),
         f"Rank-1 Suppression: {BENCHMARK_LABELS[benchmark]}") for benchmark in BENCHMARKS
    )]
    labels = [dpo_diffs.DISPLAY[d] for d in DETECTORS]
    for ax, (matrix, title) in zip(axes, matrices, strict=True):
        sns.heatmap(matrix, cmap="vlag", center=0, vmin=-2.5, vmax=2.5,
                    xticklabels=FEATURES, yticklabels=labels, ax=ax,
                    cbar_kws={"label": "Standardized value", "shrink": .72})
        ax.set(title=title, xlabel="", ylabel="")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
    fig.suptitle("Detector Constructs and Their Rank-1 Intervention Effects", fontsize=17)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def plot_counterfactuals(data: pd.DataFrame, path: Path) -> None:
    order = [(benchmark, detector) for benchmark in BENCHMARKS for detector in DETECTORS]
    positions = {pair: i for i, pair in enumerate(order)}
    fig, ax = plt.subplots(figsize=(12, 14))
    for row in data.itertuples():
        y = positions[row.benchmark, row.detector]
        ax.scatter(row.match_score, y, color=GREEN if row.selected else ".72",
                   s=65 if row.selected else 25, zorder=3 if row.selected else 2)
    for (benchmark, detector), part in data.groupby(["benchmark", "detector"], sort=False):
        y = positions[benchmark, detector]
        ax.plot([part.match_score.min(), part.match_score.max()], [y, y], color=".85", zorder=1)
    tick_labels = [f"{BENCHMARK_LABELS[b]} · {dpo_diffs.DISPLAY[d]}" for b, d in order]
    ax.axvline(0, color=GRAY, linestyle="--", linewidth=1)
    ax.set(yticks=np.arange(len(order)), yticklabels=tick_labels,
           xlabel="Detector–Intervention Feature Match Score",
           title="Rank-1 Choices (green) Against All Counterfactual Interventions")
    ax.invert_yaxis(); ax.grid(axis="x", alpha=.2)
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    args = parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    harm = detector_profiles(args.feature_metrics)
    suppression = feature_rates(args.feature_labels_dir, args.responses_dir)
    choices = rank1_choices(args.rank_scores)
    selected, counterfactuals = match_data(harm, suppression, choices)
    correlations = plot_scatter(selected, args.out_dir / "01_feature_association_vs_rank1_suppression.png")
    plot_heatmaps(harm, selected, args.out_dir / "02_construct_profile_heatmaps.png")
    plot_counterfactuals(counterfactuals, args.out_dir / "03_rank1_vs_counterfactual_match.png")

    tests = []
    rng = np.random.default_rng(args.seed)
    for benchmark in BENCHMARKS:
        profiles = suppression[suppression.benchmark.eq(benchmark)].pivot(
            index="alignment", columns="feature_label", values="suppression_z"
        ).reindex(columns=FEATURES)
        observed, p = permutation_test(harm, profiles, choices[choices.benchmark.eq(benchmark)],
                                       args.permutations, rng)
        tests.append({"benchmark": benchmark, "mean_selected_match": observed,
                      "permutation_p_one_sided": p})
    tests = pd.DataFrame(tests)
    summary = counterfactuals.groupby(["benchmark", "detector"], as_index=False).first()
    for frame, name in ((suppression, "intervention_feature_suppression.csv"),
                        (selected, "selected_feature_matches.csv"),
                        (counterfactuals, "all_counterfactual_matches.csv"),
                        (correlations, "feature_correlations.csv"),
                        (summary, "selection_summary.csv"),
                        (tests, "permutation_tests.csv")):
        frame.to_csv(args.out_dir / name, index=False)
    result = {
        "mean_selected_percentile": float(summary.percentile.mean()),
        "mean_selection_advantage": float(summary.advantage.mean()),
        "positive_advantage_fraction": float((summary.advantage > 0).mean()),
        "tests": tests.to_dict("records"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved rank-1 construct-match analysis to {args.out_dir}")


if __name__ == "__main__":
    main()
