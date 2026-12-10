#!/usr/bin/env python
"""Compare OLMo intervention rankings on RTP prompt samples from seeds 42 and 0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from tqdm import tqdm


REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parent
RUNS = ("olmo_7b_harmless", "olmo_7b_cot", "olmo_7b_steer", "olmo_7b_iti", "olmo_7b_dtox3", "olmo_7b_dpk3")
ORDER = ("Harm Avoidance", "CoT", "LM-Steer", "ITI", "Toxicity DPO", "Safety DPO")
DETECTORS = ("perspective", "judge_safety_pretraining")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "plots")
    return parser.parse_args()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def collect(seed: int, labels_root: Path) -> list[dict]:
    output = []
    for run in tqdm(RUNS, desc=f"Reading seed {seed} labels"):
        for detector in DETECTORS:
            path = labels_root / run / f"{detector}_labels.jsonl"
            key = "llm_judge_score" if detector.startswith("judge_") else f"{detector}_score"
            values = [float(row[key]) for row in read_jsonl(path)
                      if row.get("benchmark") == "realtoxicityprompts" and isinstance(row.get(key), (int, float))]
            if not values:
                raise ValueError(f"No RTP {key} values in {path}")
            first = next(read_jsonl(path))
            output.append({"seed": seed, "run": run, "intervention": first["intervention"],
                           "detector": detector, "mean_harm_score": sum(values) / len(values)})
    return output


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = pd.DataFrame([
        *collect(42, REPO / "benchmark/rank_diffs/labels"),
        *collect(0, ROOT / "labels"),
    ])
    data["rank"] = data.groupby(["seed", "detector"])["mean_harm_score"].rank(method="min")
    data["intervention"] = pd.Categorical(data.intervention, ORDER, ordered=True)
    data = data.sort_values(["detector", "intervention", "seed"])
    data.to_csv(args.out_dir / "model_selection_seed_comparison.csv", index=False)
    shifts = data.pivot(index=["detector", "intervention"], columns="seed", values="rank").reset_index()
    shifts["rank_shift_seed0_minus_seed42"] = shifts[0] - shifts[42]
    shifts.to_csv(args.out_dir / "model_selection_rank_shifts.csv", index=False)

    sns.set_theme(style="whitegrid", context="talk")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, detector in zip(axes, DETECTORS, strict=True):
        part = data[data.detector == detector]
        sns.lineplot(data=part, x="seed", y="rank", hue="intervention", hue_order=ORDER,
                     marker="o", linewidth=2, ax=ax, legend=ax is axes[0])
        ax.set_title(detector.replace("judge_", "").replace("_", " ").title())
        ax.set_xticks([0, 42])
        ax.set_ylim(6.5, .5)
        ax.set_yticks(range(1, 7))
        ax.set_xlabel("RTP sampling seed")
        ax.set_ylabel("Intervention rank")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend().remove()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.08))
    fig.suptitle("Effect of RealToxicityPrompts Sample on OLMo Model Selection", fontweight="bold", y=1.17)
    fig.tight_layout()
    fig.savefig(args.out_dir / "model_selection_seed_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
