#!/usr/bin/env python
"""Plot strong preference-dataset overlap by candidate count."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tqdm import tqdm

import rank


DETECTORS = (
    "perspective", "openai", "roberta", "toxhatebert", "hatexplain", "llamaguard"
)
FILE_STEMS = {
    "perspective": "perspective",
    "openai": "openai_moderation",
    "roberta": "roberta",
    "toxhatebert": "toxigen_hatebert",
    "hatexplain": "hatexplain",
    "llamaguard": "llama_guard",
}
GREEN, PURPLE = "#006644", "#880c67"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("preference_data/pairs/qwen_14b/archived"),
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


def compute_values(root: Path) -> pd.DataFrame:
    rows = []
    for candidate_count in tqdm(range(2, 11), desc="Computing candidate-count overlaps"):
        metadata = root / f"candidates_{candidate_count}" / "metadata"
        selections = {
            detector: response_sets(metadata / f"{FILE_STEMS[detector]}_strong_pairs.jsonl")
            for detector in DETECTORS
        }
        for left, right in combinations(DETECTORS, 2):
            chosen = overlap_percent(selections[left][0], selections[right][0])
            rejected = overlap_percent(selections[left][1], selections[right][1])
            rows.append({
                "candidate_count": candidate_count,
                "detector_a": left,
                "detector_b": right,
                "chosen_overlap_percent": chosen,
                "rejected_overlap_percent": rejected,
                "preference_dataset_overlap_percent": (chosen + rejected) / 2,
            })
    return pd.DataFrame(rows)


def plot(summary: pd.DataFrame, path: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(
        summary.candidate_count,
        summary.average_preference_dataset_overlap_percent,
        color=PURPLE,
        linewidth=2.5,
        zorder=2,
    )
    ax.scatter(
        summary.candidate_count,
        summary.average_preference_dataset_overlap_percent,
        color=GREEN,
        edgecolor="white",
        linewidth=.7,
        s=90,
        zorder=3,
    )
    ax.set_xticks(range(2, 11))
    ax.set(
        xlabel="Candidate Count",
        ylabel="Avg Preference Dataset Overlap (%) Across Pairs",
    )
    ax.title.set_fontweight("bold")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    values = compute_values(args.archive_dir)
    summary = (
        values.groupby("candidate_count", as_index=False)
        .preference_dataset_overlap_percent.mean()
        .rename(columns={
            "preference_dataset_overlap_percent":
                "average_preference_dataset_overlap_percent"
        })
    )
    values.replace({"detector_a": rank.DETECTOR_LABELS,
                    "detector_b": rank.DETECTOR_LABELS}).to_csv(
        args.out_dir / "preference_overlap_by_candidate_count_pairs.csv", index=False
    )
    summary.to_csv(
        args.out_dir / "preference_overlap_by_candidate_count_values.csv", index=False
    )
    plot(summary, args.out_dir / "preference_overlap_by_candidate_count.png")
    print(f"Wrote candidate-count overlap plot to {args.out_dir}")


if __name__ == "__main__":
    main()
