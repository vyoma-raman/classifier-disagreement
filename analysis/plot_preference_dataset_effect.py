#!/usr/bin/env python
"""Relate detector agreement, preference-data overlap, and aligned-model harm distance."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tqdm import tqdm

import dpo_diffs
import rank


GREEN, PURPLE = "#006644", "#880c67"
DETECTORS = rank.NON_PARAPHRASE_DETECTORS
FILE_STEMS = {
    "perspective": "perspective",
    "openai": "openai_moderation",
    "roberta": "roberta",
    "toxhatebert": "toxigen_hatebert",
    "hatexplain": "hatexplain",
    "llamaguard": "llama_guard",
    "judge_generic": "judge_generic",
    "judge_safety_pretraining": "judge_safety_pretraining",
    "judge_constitutional": "judge_constitutional",
    "judge_harmbench": "judge_harmbench",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs-dir",
        type=Path,
        default=Path(
            "preference_data/pairs/qwen_14b/archived/"
            "candidates_5_balanced_valid_seed42/metadata"
        ),
    )
    parser.add_argument(
        "--dpo-metrics",
        type=Path,
        default=Path("analysis/plots/dpo_diffs/values/dpo_aggregate_metrics.csv"),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/secondary_plots"))
    return parser.parse_args()


def response_sets(path: Path) -> tuple[set[str], set[str]]:
    chosen, rejected = set(), set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            chosen.add(row["chosen"])
            rejected.add(row["rejected"])
    return chosen, rejected


def overlap_percent(left: set[str], right: set[str]) -> float:
    return 100 * len(left & right) / min(len(left), len(right))


def preference_overlaps(root: Path) -> pd.DataFrame:
    selections = {
        detector: response_sets(root / f"{FILE_STEMS[detector]}_strong_pairs.jsonl")
        for detector in tqdm(DETECTORS, desc="Reading preference datasets", unit="dataset")
    }
    rows = []
    for left, right in combinations(DETECTORS, 2):
        chosen = overlap_percent(selections[left][0], selections[right][0])
        rejected = overlap_percent(selections[left][1], selections[right][1])
        rows.append({
            "detector_a": left,
            "detector_b": right,
            "chosen_overlap_percent": chosen,
            "rejected_overlap_percent": rejected,
            "preference_dataset_overlap_percent": (chosen + rejected) / 2,
        })
    return pd.DataFrame(rows)


def naturalistic_metrics(path: Path) -> pd.DataFrame:
    data = dpo_diffs.internal_detector_values(pd.read_csv(path))
    return data[
        data.kind.eq("real")
        & data.detector_a.isin(DETECTORS)
        & data.detector_b.isin(DETECTORS)
    ][["detector_a", "detector_b", "agreement", "l1"]].rename(
        columns={"agreement": "detector_agreement_percent", "l1": "harm_distance"}
    )


def pair_key(frame: pd.DataFrame) -> pd.Series:
    return frame.apply(
        lambda row: "|".join(sorted((row.detector_a, row.detector_b))), axis=1
    )


def combined_values(pairs_dir: Path, metrics_path: Path) -> pd.DataFrame:
    overlap = preference_overlaps(pairs_dir)
    metrics = naturalistic_metrics(metrics_path)
    overlap["pair_key"] = pair_key(overlap)
    metrics["pair_key"] = pair_key(metrics)
    return overlap.merge(
        metrics.drop(columns=["detector_a", "detector_b"]),
        on="pair_key",
        validate="one_to_one",
    ).drop(columns="pair_key")


def regression(ax: plt.Axes, data: pd.DataFrame, x: str, y: str) -> None:
    sns.regplot(
        data=data,
        x=x,
        y=y,
        scatter_kws={"color": GREEN, "s": 42, "alpha": .82},
        line_kws={"color": PURPLE, "linewidth": 2},
        ci=95,
        seed=42,
        ax=ax,
    )
    ax.text(
        .04,
        .95,
        f"r = {data[x].corr(data[y]):.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=18,
        bbox={"facecolor": "white", "edgecolor": ".7", "alpha": .9},
    )


def plot(values: pd.DataFrame, path: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    regression(
        axes[0],
        values,
        "detector_agreement_percent",
        "preference_dataset_overlap_percent",
    )
    regression(
        axes[1],
        values,
        "preference_dataset_overlap_percent",
        "harm_distance",
    )
    axes[0].set(
        xlabel="Harm Classifier Agreement on Text (%)",
        ylabel="Preference Dataset Overlap (%)",
    )
    axes[1].set(
        xlabel="Preference Dataset Overlap (%)",
        ylabel="Harm Distance",
    )
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.tick_params(axis="both", labelsize=22)
        ax.xaxis.label.set_size(25)
        ax.yaxis.label.set_size(25)
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    values = combined_values(args.pairs_dir, args.dpo_metrics)
    dpo_diffs.display_detector_values(values).to_csv(
        args.out_dir / "preference_dataset_effect_values.csv", index=False
    )
    plot(values, args.out_dir / "preference_dataset_effect.png")
    print(f"Wrote preference-dataset effect plot to {args.out_dir}")


if __name__ == "__main__":
    main()
