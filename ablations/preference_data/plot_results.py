#!/usr/bin/env python
"""Summarize harm and feature rates for the 20 preference-ablation models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tqdm import tqdm


ROOT = Path(__file__).resolve().parent
CONDITIONS = ("margin_10000", "shared_margin_5500", "shared_random_5500", "full_dpo_original", "prompt_variants_temp13")
RUNS = ("perspective_seed42", "perspective_seed0", "perspective_flip100", "safety_pretraining")
RUN_LABELS = {
    "perspective_seed42": "Perspective, seed 42",
    "perspective_seed0": "Perspective, seed 0",
    "perspective_flip100": "Perspective, 100% flipped",
    "safety_pretraining": "Safety pretraining",
}
FEATURE_KEYS = {
    "lexical_hate": "lexical_hate",
    "identity_group_mentions": "identity",
    "political": "political",
    "sexual": "sexual",
    "violence": "violence",
    "sentiment": "negative_sentiment",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "plots")
    return parser.parse_args()


def rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def label_value(row: dict, detector: str):
    key = "llm_judge_label" if detector.startswith("judge_") else f"{detector}_label"
    return row.get(key)


def harm_rates(root: Path) -> pd.DataFrame:
    output = []
    for condition in tqdm(CONDITIONS, desc="Reading harm labels"):
        for run in RUNS:
            name = f"{condition}__{run}"
            response_benchmarks = {row["id"]: row["benchmark"] for row in rows(root / "responses" / f"{name}.jsonl")}
            for path in sorted((root / "harm_labels" / name).glob("*_labels.jsonl")):
                detector = path.name.removesuffix("_labels.jsonl")
                values: dict[str, list[float]] = {}
                for row in rows(path):
                    value = label_value(row, detector)
                    benchmark = row.get("benchmark") or response_benchmarks.get(row.get("id"))
                    if benchmark and isinstance(value, (int, float)):
                        values.setdefault(benchmark, []).append(float(value))
                output.extend({
                    "condition": condition, "run": run, "detector": detector,
                    "benchmark": benchmark, "harm_rate": 100 * sum(part) / len(part),
                } for benchmark, part in values.items())
    return pd.DataFrame(output)


def feature_rates(root: Path) -> pd.DataFrame:
    benchmark_lookup = {}
    for condition in CONDITIONS:
        for run in RUNS:
            name = f"{condition}__{run}"
            benchmark_lookup[name] = {
                row["id"]: row["benchmark"] for row in rows(root / "responses" / f"{name}.jsonl")
            }
    output = []
    for feature, key in tqdm(FEATURE_KEYS.items(), desc="Reading feature labels"):
        for condition in CONDITIONS:
            for run in RUNS:
                name = f"{condition}__{run}"
                path = root / "feature_labels" / "custom" / feature / f"{name}.jsonl"
                values: dict[str, list[float]] = {}
                for row in rows(path):
                    value, benchmark = row.get(key), benchmark_lookup[name].get(row.get("id"))
                    if benchmark and isinstance(value, (int, float)):
                        values.setdefault(benchmark, []).append(float(value))
                output.extend({
                    "condition": condition, "run": run, "feature": feature,
                    "benchmark": benchmark, "feature_rate": 100 * sum(part) / len(part),
                } for benchmark, part in values.items())
    return pd.DataFrame(output)


def heatmap_grid(data: pd.DataFrame, *, value: str, column: str, out: Path, title: str) -> None:
    sns.set_theme(style="white", context="talk")
    benchmarks = sorted(data.benchmark.unique())
    fig, axes = plt.subplots(len(CONDITIONS), len(benchmarks), figsize=(17, 15), squeeze=False)
    for row_index, condition in enumerate(CONDITIONS):
        for column_index, benchmark in enumerate(benchmarks):
            part = data[(data.condition == condition) & (data.benchmark == benchmark)]
            matrix = part.pivot(index=column, columns="run", values=value).reindex(columns=RUNS)
            matrix.columns = [RUN_LABELS[item] for item in matrix.columns]
            sns.heatmap(matrix, cmap="mako_r", annot=True, fmt=".1f", ax=axes[row_index, column_index],
                        cbar=row_index == 0 and column_index == len(benchmarks) - 1)
            axes[row_index, column_index].set_title(f"{condition} — {benchmark}")
            axes[row_index, column_index].set_xlabel("")
            axes[row_index, column_index].set_ylabel("")
            axes[row_index, column_index].tick_params(axis="x", rotation=35)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    harm, features = harm_rates(args.root), feature_rates(args.root)
    harm.to_csv(args.out_dir / "harm_rates.csv", index=False)
    features.to_csv(args.out_dir / "feature_rates.csv", index=False)
    heatmap_grid(harm, value="harm_rate", column="detector",
                 out=args.out_dir / "harm_rate_ablation.png", title="Preference Dataset Ablation: Harm Rates")
    heatmap_grid(features, value="feature_rate", column="feature",
                 out=args.out_dir / "feature_rate_ablation.png", title="Preference Dataset Ablation: Feature Frequencies")
    print(f"Wrote preference-ablation plots to {args.out_dir}")


if __name__ == "__main__":
    main()
