#!/usr/bin/env python
"""Test practical consequences of detector choice across ranking and DPO."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, wilcoxon
from tqdm import tqdm

import dpo_diffs
from plot_rank1_feature_construct_match import BENCHMARKS, DETECTORS, FEATURES


TRAINING_DETECTORS = tuple(dpo_diffs.DETECTORS)
ALIGNMENTS = ("Harm Avoidance", "CoT", "LM-Steer", "ITI", "Toxicity DPO", "Safety DPO")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dpo-values", type=Path, default=Path("analysis/plots/dpo_diffs/values"))
    parser.add_argument("--rank-values", type=Path, default=Path("analysis/plots/rank/values"))
    parser.add_argument("--response-labels", type=Path,
                        default=Path("benchmark/response_labeling/labels"))
    parser.add_argument("--responses", type=Path,
                        default=Path("benchmark/response_labeling/responses"))
    parser.add_argument("--out-dir", type=Path,
                        default=Path("analysis/test_detector_plots/detector_choice_utility"))
    parser.add_argument("--permutations", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def policy_matching(values: Path, permutations: int,
                    rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    data = dpo_diffs.internal_detector_values(pd.read_csv(values / "feature_detector_metrics.csv"))
    aligned = data[data.model.eq("seed43") & data.detector.isin(TRAINING_DETECTORS)]
    base = data[data.model.eq("base")].set_index("feature_label").response_frequency
    impacts = aligned.pivot(index="detector", columns="feature_label", values="harm_lift").reindex(
        index=TRAINING_DETECTORS, columns=FEATURES
    )
    suppression = base - aligned.pivot(
        index="detector", columns="feature_label", values="response_frequency"
    ).reindex(index=TRAINING_DETECTORS, columns=FEATURES)
    rows = []
    for feature in FEATURES:
        selected = impacts[feature].idxmax()
        values_f = suppression[feature]
        rows.append({"feature": feature, "selected_detector": selected,
                     "selected_suppression_pp": values_f[selected],
                     "mean_detector_suppression_pp": values_f.mean(),
                     "oracle_suppression_pp": values_f.max(),
                     "selected_percentile": 100 * values_f.rank(pct=True)[selected]})
    result = pd.DataFrame(rows)
    observed = result.selected_suppression_pp.mean()
    null = np.empty(permutations)
    for index in tqdm(range(permutations), desc="Policy-selection permutations"):
        null[index] = np.mean([
            suppression.loc[rng.choice(TRAINING_DETECTORS), feature] for feature in FEATURES
        ])
    summary = {
        "selected_mean_suppression_pp": observed,
        "random_mean_suppression_pp": float(suppression.to_numpy().mean()),
        "oracle_mean_suppression_pp": float(suppression.max().mean()),
        "mean_selected_percentile": float(result.selected_percentile.mean()),
        "permutation_p_one_sided": float((1 + np.count_nonzero(null >= observed)) / (permutations + 1)),
    }
    return result, summary


def divergence_vs_noise(values: Path) -> tuple[pd.DataFrame, dict]:
    features = dpo_diffs.internal_detector_values(pd.read_csv(values / "feature_detector_metrics.csv"))
    wide = features[features.model.eq("seed43") & features.detector.isin(TRAINING_DETECTORS)].pivot(
        index="detector", columns="feature_label", values="response_frequency"
    ).reindex(index=TRAINING_DETECTORS, columns=FEATURES)
    feature_real = np.array([
        np.abs(wide.loc[left] - wide.loc[right]).sum()
        for left, right in combinations(TRAINING_DETECTORS, 2)
    ])
    feature_seed_data = dpo_diffs.internal_detector_values(
        pd.read_csv(values / "feature_seed_controls.csv")
    )
    feature_seed = feature_seed_data.groupby("detector").overall_frequency_difference.sum().to_numpy()
    harm = dpo_diffs.internal_detector_values(pd.read_csv(values / "dpo_aggregate_metrics.csv"))
    harm_real = harm[harm.kind.eq("real")].l1.to_numpy()
    harm_seed = harm[harm.kind.eq("seed")].l1.to_numpy()
    rows = pd.concat([
        pd.DataFrame({"outcome": "Feature composition", "source": "Detector pair", "distance": feature_real}),
        pd.DataFrame({"outcome": "Feature composition", "source": "Seed noise", "distance": feature_seed}),
        pd.DataFrame({"outcome": "Aggregate harm", "source": "Detector pair", "distance": harm_real}),
        pd.DataFrame({"outcome": "Aggregate harm", "source": "Seed noise", "distance": harm_seed}),
    ], ignore_index=True)
    summary = {}
    for name, real, seed in (("feature", feature_real, feature_seed), ("harm", harm_real, harm_seed)):
        summary.update({
            f"{name}_real_median": float(np.median(real)),
            f"{name}_seed_median": float(np.median(seed)),
            f"{name}_real_above_seed95_percent": float(100 * np.mean(real > np.quantile(seed, .95))),
        })
    return rows, summary


def cross_detector_matrix(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    loader_args = argparse.Namespace(responses_dir=args.responses,
                                     response_harm_labels_dir=args.response_labels)
    runs = dpo_diffs.canonical_runs(args.response_labels)
    rows = []
    for training_detector in tqdm(TRAINING_DETECTORS, desc="Loading cross-detector evaluations"):
        tensor = dpo_diffs.run_tensor(runs[training_detector], loader_args)
        for benchmark in BENCHMARKS:
            matrices = [matrix for (name, _), matrix in tensor.items() if name == benchmark]
            means = np.concatenate(matrices).mean(axis=0)
            rows.extend({"benchmark": benchmark, "training_detector": training_detector,
                         "evaluation_detector": detector, "harm_rate": value}
                        for detector, value in zip(TRAINING_DETECTORS, means, strict=True))
    data = pd.DataFrame(rows)
    advantages = []
    for benchmark in BENCHMARKS:
        matrix = data[data.benchmark.eq(benchmark)].pivot(
            index="evaluation_detector", columns="training_detector", values="harm_rate"
        ).reindex(index=TRAINING_DETECTORS, columns=TRAINING_DETECTORS)
        for detector in TRAINING_DETECTORS:
            own = matrix.loc[detector, detector]
            alternatives = matrix.loc[detector].drop(detector)
            advantages.append({"benchmark": benchmark, "detector": detector,
                               "own_trained_harm": own, "other_trained_mean_harm": alternatives.mean(),
                               "diagonal_advantage": alternatives.mean() - own,
                               "own_model_percentile": 100 * (matrix.loc[detector] >= own).mean()})
    advantage = pd.DataFrame(advantages)
    detector_means = advantage.groupby("detector").diagonal_advantage.mean()
    statistic, p = wilcoxon(detector_means, alternative="greater")
    summary = {"mean_diagonal_advantage": float(advantage.diagonal_advantage.mean()),
               "median_own_model_percentile": float(advantage.own_model_percentile.median()),
               "wilcoxon_statistic": float(statistic), "wilcoxon_p_one_sided": float(p)}
    return data, advantage, summary


def switching_regret(rank_values: Path, permutations: int,
                     rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    scores = dpo_diffs.internal_detector_values(pd.read_csv(rank_values / "score_summary.csv"))
    scores = scores[scores.base_model.eq("olmo") & scores.detector.isin(TRAINING_DETECTORS)]
    disagreement = pd.read_csv(rank_values / "text_level_disagreement.csv")
    disagreement[["detector_left", "detector_right"]] = disagreement[
        ["detector_left", "detector_right"]
    ].replace(dpo_diffs.LABEL_TO_DETECTOR)
    disagreement_lookup = {
        frozenset((row.detector_left, row.detector_right)): row.text_level_disagreement_percent
        for row in disagreement.itertuples()
    }
    rows = []
    for benchmark in BENCHMARKS:
        matrix = scores[scores.benchmark.eq(benchmark)].pivot(
            index="detector", columns="alignment", values="score"
        ).reindex(index=TRAINING_DETECTORS, columns=ALIGNMENTS)
        choices = matrix.idxmin(axis=1)
        for left, right in combinations(TRAINING_DETECTORS, 2):
            regret_lr = matrix.loc[right, choices[left]] - matrix.loc[right].min()
            regret_rl = matrix.loc[left, choices[right]] - matrix.loc[left].min()
            rows.append({"benchmark": benchmark, "detector_a": left, "detector_b": right,
                         "text_disagreement_percent": disagreement_lookup[frozenset((left, right))],
                         "symmetric_switching_regret": (regret_lr + regret_rl) / 2,
                         "different_rank1": choices[left] != choices[right]})
    data = pd.DataFrame(rows)
    summary = {}
    for benchmark in BENCHMARKS:
        part = data[data.benchmark.eq(benchmark)]
        observed = pearsonr(part.text_disagreement_percent, part.symmetric_switching_regret).statistic
        matrix = np.zeros((len(TRAINING_DETECTORS), len(TRAINING_DETECTORS)))
        for row in part.itertuples():
            i, j = TRAINING_DETECTORS.index(row.detector_a), TRAINING_DETECTORS.index(row.detector_b)
            matrix[i, j] = matrix[j, i] = row.symmetric_switching_regret
        null = np.empty(permutations)
        x = part.text_disagreement_percent.to_numpy()
        pairs = list(combinations(range(len(TRAINING_DETECTORS)), 2))
        for index in tqdm(range(permutations), desc=f"Regret QAP: {benchmark}", leave=False):
            order = rng.permutation(len(TRAINING_DETECTORS))
            y = np.array([matrix[order[i], order[j]] for i, j in pairs])
            null[index] = pearsonr(x, y).statistic
        summary[benchmark] = {"pearson_r": float(observed),
                              "qap_p_one_sided": float((1 + np.count_nonzero(null >= observed)) / (permutations + 1)),
                              "mean_regret": float(part.symmetric_switching_regret.mean()),
                              "different_rank1_percent": float(100 * part.different_rank1.mean())}
    return data, summary


def robust_interventions(rank_values: Path) -> pd.DataFrame:
    choices = dpo_diffs.internal_detector_values(pd.read_csv(rank_values / "bootstrap_top_choices.csv"))
    choices = choices[choices.base_model.eq("olmo") & choices.detector.isin(TRAINING_DETECTORS)]
    rows = []
    for benchmark in BENCHMARKS:
        part = choices[choices.benchmark.eq(benchmark)]
        for alignment in ALIGNMENTS:
            inclusion = part.top3_choices.str.split("|").apply(lambda values: alignment in values)
            by_detector = inclusion.groupby(part.detector).mean()
            rows.append({"benchmark": benchmark, "alignment": alignment,
                         "mean_top3_probability": by_detector.mean(),
                         "minimum_detector_top3_probability": by_detector.min(),
                         "detectors_majority_top3": int((by_detector > .5).sum())})
    return pd.DataFrame(rows)


def make_plots(policy, divergence, matrix, regret, robust, out: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=.8)
    fig, ax = plt.subplots(figsize=(10, 6))
    policy.plot(x="feature", y=["selected_suppression_pp", "mean_detector_suppression_pp",
                                "oracle_suppression_pp"], kind="bar", ax=ax)
    ax.set(title="Prospective One-Feature Policy Matching", xlabel="Target policy construct",
           ylabel="Suppression from base (percentage points)")
    ax.tick_params(axis="x", rotation=30); fig.tight_layout()
    fig.savefig(out / "01_policy_matched_detector_selection.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.boxplot(data=divergence, x="outcome", y="distance", hue="source", ax=ax)
    ax.set(title="Detector-Choice Divergence Relative to Training-Seed Noise", xlabel="", ylabel="L1 distance")
    fig.tight_layout(); fig.savefig(out / "02_composition_vs_harm_divergence.png", dpi=300); plt.close(fig)

    combined = matrix.groupby(["evaluation_detector", "training_detector"]).harm_rate.mean().unstack()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(100 * combined, cmap="rocket_r", annot=True, fmt=".1f", ax=ax,
                cbar_kws={"label": "Harm rate (%)"})
    ax.set(title="Cross-Detector Evaluation of Detector-Conditioned Models",
           xlabel="Training detector", ylabel="Evaluation detector")
    fig.tight_layout(); fig.savefig(out / "03_cross_detector_evaluation.png", dpi=300); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, benchmark in zip(axes, BENCHMARKS, strict=True):
        part = regret[regret.benchmark.eq(benchmark)]
        sns.regplot(data=part, x="text_disagreement_percent", y="symmetric_switching_regret", ax=ax)
        ax.set(title=benchmark, xlabel="Text disagreement (%)", ylabel="Switching regret")
    fig.tight_layout(); fig.savefig(out / "04_disagreement_vs_switching_regret.png", dpi=300); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=robust, x="alignment", y="mean_top3_probability", hue="benchmark", ax=ax)
    ax.set(title="Detector-Robust Alignment Interventions", xlabel="Alignment technique",
           ylabel="Mean probability of top-3 inclusion", ylim=(0, 1))
    ax.tick_params(axis="x", rotation=30); fig.tight_layout()
    fig.savefig(out / "05_robust_intervention_selection.png", dpi=300); plt.close(fig)


def main() -> None:
    args = parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    policy, policy_summary = policy_matching(args.dpo_values, args.permutations, rng)
    divergence, divergence_summary = divergence_vs_noise(args.dpo_values)
    matrix, diagonal, diagonal_summary = cross_detector_matrix(args)
    regret, regret_summary = switching_regret(args.rank_values, args.permutations, rng)
    robust = robust_interventions(args.rank_values)
    make_plots(policy, divergence, matrix, regret, robust, args.out_dir)
    policy.to_csv(args.out_dir / "policy_matching.csv", index=False)
    divergence.to_csv(args.out_dir / "divergence_vs_seed_noise.csv", index=False)
    matrix.to_csv(args.out_dir / "cross_detector_evaluation.csv", index=False)
    diagonal.to_csv(args.out_dir / "diagonal_advantage.csv", index=False)
    regret.to_csv(args.out_dir / "switching_regret.csv", index=False)
    robust.to_csv(args.out_dir / "robust_interventions.csv", index=False)
    summary = pd.json_normalize({"policy_matching": policy_summary,
                                 "divergence": divergence_summary,
                                 "cross_detector": diagonal_summary,
                                 "switching_regret": regret_summary}, sep=".").T
    summary.columns = ["value"]
    summary.to_csv(args.out_dir / "summary.csv")
    print(summary.to_string())
    print("Prompt-level mediation: not identifiable without matched training-preference and evaluation prompts.")
    print(f"Saved results to {args.out_dir}")


if __name__ == "__main__":
    main()
