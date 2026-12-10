#!/usr/bin/env python
"""Plot detector agreement against aligned-model L1 across all harm labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
ABLATION_ROOT = ROOT / "ablations" / "preference_data"
ORIGINAL_RESPONSES = ROOT / "benchmark" / "response_labeling" / "responses"
ORIGINAL_LABELS = ROOT / "benchmark" / "response_labeling" / "labels"
AGREEMENT_CSV = ROOT / "analysis" / "plots" / "dpo_diffs" / "values" / "detector_agreement.csv"

DETECTORS = (
    "perspective",
    "openai",
    "roberta",
    "toxhatebert",
    "hatexplain",
    "llamaguard",
    "judge_generic",
    "judge_safety_pretraining",
    "judge_constitutional",
    "judge_harmbench",
)
PALETTE = ("#880c67", "#81a28b", "#6570ab", "#fab255", "#006644")
CONDITIONS = {
    "Original": None,
    "10,000 Pairs": "margin_10000",
    "Shared Prompts": "shared_margin_5500",
    "Random Pairs": "shared_random_5500",
    "Full DPO": "full_dpo_original",
}
RUNS = {
    "perspective_seed42": "olmo_7b_perspective_strong_5candidates_balanced_no_hh_rlhf",
    "perspective_seed0": "olmo_7b_perspective_strong_5candidates_balanced_no_hh_rlhf_flip0pct_seed0",
    "perspective_flip100": "olmo_7b_perspective_strong_5candidates_balanced_no_hh_rlhf_flip100pct",
    "safety_pretraining": (
        "olmo_7b_judge_safety_pretraining_strong_qwen14b_5candidates_balanced_no_hh_rlhf"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ABLATION_ROOT / "plots")
    return parser.parse_args()


def read_rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def response_groups(path: Path) -> dict[tuple[str, str], list[str]]:
    grouped: dict[tuple[str, str], list[str]] = {}
    for row in read_rows(path):
        grouped.setdefault((row["benchmark"], row["prompt_id"]), []).append(row["id"])
    return grouped


def label_map(path: Path, detector: str, ids: set[str]) -> dict[str, int]:
    keys = (f"{detector}_label", "llm_judge_label", "label")
    output = {}
    for row in read_rows(path):
        value = next((row.get(key) for key in keys if row.get(key) is not None), None)
        if row["id"] in ids and value is not None:
            output[row["id"]] = int(value)
    return output


def harm_tensor(response_path: Path, labels_dir: Path) -> dict[tuple[str, str], np.ndarray]:
    grouped = response_groups(response_path)
    response_ids = {item for group in grouped.values() for item in group}
    labels = [
        label_map(labels_dir / f"{detector}_labels.jsonl", detector, response_ids)
        for detector in DETECTORS
    ]
    output = {}
    for key, group_ids in grouped.items():
        ids = sorted(group_ids)[:10]
        if len(ids) == 10 and all(item in detector_labels for item in ids for detector_labels in labels):
            output[key] = np.asarray(
                [[detector_labels[item] for detector_labels in labels] for item in ids],
                dtype=np.int8,
            )
    return output


def aggregate_l1(left: dict[tuple[str, str], np.ndarray],
                 right: dict[tuple[str, str], np.ndarray]) -> tuple[float, int]:
    shared = sorted(set(left) & set(right))
    if not shared:
        raise RuntimeError("Model pair has no shared fully labeled prompts")
    left_profile = np.concatenate([left[key] for key in shared]).mean(0)
    right_profile = np.concatenate([right[key] for key in shared]).mean(0)
    return float(10 * np.abs(left_profile - right_profile).sum()), len(shared)


def detector_agreement() -> float:
    data = pd.read_csv(AGREEMENT_CSV)
    pair = data[
        data.detector_a.eq("Perspective")
        & data.detector_b.eq("Safety Pretraining Judge")
    ]
    if len(pair) != 1:
        raise RuntimeError("Could not uniquely resolve Perspective/Safety Pretraining agreement")
    return float(pair.agreement.iloc[0])


def build_data() -> pd.DataFrame:
    agreement = detector_agreement()
    output = []
    for condition, directory in tqdm(CONDITIONS.items(), desc="Computing conditions"):
        tensors = {}
        for run, original_name in RUNS.items():
            if directory is None:
                response_path = ORIGINAL_RESPONSES / f"{original_name}.jsonl"
                labels_dir = ORIGINAL_LABELS / original_name
            else:
                name = f"{directory}__{run}"
                response_path = ABLATION_ROOT / "responses" / f"{name}.jsonl"
                labels_dir = ABLATION_ROOT / "harm_labels" / name
            tensors[run] = harm_tensor(response_path, labels_dir)

        comparisons = (
            ("Original vs. 0% Flip", "Synthetic", 100.0, "perspective_seed42", "perspective_seed0"),
            ("Original vs. 100% Flip", "Synthetic", 0.0, "perspective_seed42", "perspective_flip100"),
            ("Perspective vs. Safety Pretraining", "Naturalistic", agreement,
             "perspective_seed42", "safety_pretraining"),
        )
        for comparison, kind, x, left, right in comparisons:
            l1, prompt_count = aggregate_l1(tensors[left], tensors[right])
            output.append({
                "condition": condition,
                "comparison": comparison,
                "comparison_type": kind,
                "harm_detector_agreement": x,
                "l1": l1,
                "n_shared_prompts": prompt_count,
                "detectors": ",".join(DETECTORS),
            })
    return pd.DataFrame(output)


def plot(data: pd.DataFrame, path: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    palette = dict(zip(CONDITIONS, PALETTE, strict=True))
    fig, ax = plt.subplots(figsize=(11, 8))

    for condition in CONDITIONS:
        part = data[data.condition.eq(condition)]
        synthetic = part[part.comparison_type.eq("Synthetic")].sort_values(
            "harm_detector_agreement"
        )
        ax.plot(
            synthetic.harm_detector_agreement,
            synthetic.l1,
            color=palette[condition],
            linewidth=2,
            alpha=0.8,
        )
        ax.scatter(
            synthetic.harm_detector_agreement,
            synthetic.l1,
            color=palette[condition],
            marker="o",
            s=85,
            label=condition,
            zorder=3,
        )
        naturalistic = part[part.comparison_type.eq("Naturalistic")]
        ax.scatter(
            naturalistic.harm_detector_agreement,
            naturalistic.l1,
            color=palette[condition],
            marker="s",
            s=90,
            zorder=3,
        )

    condition_legend = ax.legend(title="Training condition", bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.add_artist(condition_legend)
    marker_handles = [
        plt.Line2D([], [], color="black", marker="o", linestyle="none", markersize=8,
                   label="Synthetic"),
        plt.Line2D([], [], color="black", marker="s", linestyle="none", markersize=8,
                   label="Naturalistic\n(Highest\nDisagreement\nPair)"),
    ]
    ax.legend(handles=marker_handles, title="Comparison type", bbox_to_anchor=(1.02, 0.48),
              loc="upper left")
    ax.set(
        xlabel="Harm Classifier Agreement on Text (%)",
        ylabel="Harm Distance",
        xlim=(-4, 104),
    )
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = build_data()
    csv_path = args.out_dir / "agreement_l1.csv"
    plot_path = args.out_dir / "agreement_l1.png"
    data.to_csv(csv_path, index=False)
    plot(data, plot_path)
    print(f"Wrote {csv_path}")
    print(f"Wrote {plot_path}")


if __name__ == "__main__":
    main()
