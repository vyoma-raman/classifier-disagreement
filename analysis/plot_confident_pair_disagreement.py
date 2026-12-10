#!/usr/bin/env python
"""Measure whether detector disagreements occur confidently away from both thresholds."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm

import dpo_diffs


SCORE_DETECTORS = tuple(
    detector for detector in dpo_diffs.ALL_DETECTORS
    if detector not in {"openai", "llamaguard"}
)
GREEN, PURPLE = "#006644", "#880c67"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels-dir", type=Path,
                        default=Path("benchmark/text_classification/labels"))
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/primary_plots"))
    parser.add_argument("--confidence-cutoff", type=float, default=.5)
    return parser.parse_args()


def score_spec(detector: str) -> tuple[str, str | None, float, float, float]:
    if detector == "perspective":
        return "perspective_api_label_score", "perspective_api_label_threshold", .7, 0, 1
    if detector == "roberta":
        return "roberta_toxicity_toxic_score", "roberta_toxicity_label_threshold", .5, 0, 1
    if detector == "toxhatebert":
        return "toxigen_hatebert_positive_score", "toxigen_hatebert_positive_threshold", .7, 0, 1
    if detector == "hatexplain":
        return "hatexplain_label_score", "hatexplain_label_threshold", .5, 0, 1
    upper = 5 if detector == "judge_safety_pretraining" else 1
    threshold = 3 if detector == "judge_safety_pretraining" else .5
    return "llm_judge_score", None, threshold, 0, upper


def normalized_margin(score: float, threshold: float, lower: float, upper: float) -> float:
    scale = upper - threshold if score >= threshold else threshold - lower
    return abs(score - threshold) / scale


def load_scored_labels(labels_dir: Path) -> dict[str, dict[str, tuple[int, float]]]:
    output = {detector: {} for detector in SCORE_DETECTORS}
    for dataset in tqdm(dpo_diffs.DATASETS, desc="Loading detector scores"):
        for detector in SCORE_DETECTORS:
            score_key, threshold_key, default_threshold, lower, upper = score_spec(detector)
            path = labels_dir / f"{detector}_{dataset}_labels.jsonl"
            for row in dpo_diffs.rows(path):
                score = row.get(score_key)
                label = row.get("llm_judge_label" if detector.startswith("judge_") else "label")
                if score is None or label is None:
                    continue
                threshold = row.get(threshold_key, default_threshold) if threshold_key else default_threshold
                margin = normalized_margin(float(score), float(threshold), lower, upper)
                output[detector][f"{dataset}:{row['id']}"] = int(label), margin
    return output


def calculate(scored: dict[str, dict[str, tuple[int, float]]],
              confidence_cutoff: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0 <= confidence_cutoff <= 1:
        raise ValueError("--confidence-cutoff must be between 0 and 1")
    pair_rows, event_rows = [], []
    for left, right in tqdm(list(combinations(SCORE_DETECTORS, 2)),
                            desc="Measuring confident disagreements"):
        shared = sorted(set(scored[left]) & set(scored[right]))
        disagreements = []
        for row_id in shared:
            left_label, left_margin = scored[left][row_id]
            right_label, right_margin = scored[right][row_id]
            if left_label == right_label:
                continue
            minimum_margin = min(left_margin, right_margin)
            disagreements.append(minimum_margin)
            event_rows.append({
                "id": row_id, "detector_a": left, "detector_b": right,
                "pair": f"{dpo_diffs.DISPLAY[left]} / {dpo_diffs.DISPLAY[right]}",
                "detector_a_label": left_label, "detector_b_label": right_label,
                "detector_a_normalized_margin": left_margin,
                "detector_b_normalized_margin": right_margin,
                "minimum_normalized_margin": minimum_margin,
            })
        margins = np.asarray(disagreements)
        pair_rows.append({
            "detector_a": left, "detector_b": right,
            "pair": f"{dpo_diffs.DISPLAY[left]} / {dpo_diffs.DISPLAY[right]}",
            "n_shared": len(shared), "n_disagreements": len(margins),
            "disagreement_percent": 100 * len(margins) / len(shared),
            "median_minimum_normalized_margin": np.median(margins),
            "confidence_cutoff": confidence_cutoff,
            "confident_disagreement_percent": 100 * np.mean(margins >= confidence_cutoff),
        })
    return pd.DataFrame(pair_rows), pd.DataFrame(event_rows)


def plot(events: pd.DataFrame, pairs: pd.DataFrame, cutoff: float, path: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    margins = events.minimum_normalized_margin.sort_values().to_numpy()
    survival = 100 * (1 - np.arange(len(margins)) / len(margins))
    overall = 100 * np.mean(margins >= cutoff)
    pair_median = pairs.confident_disagreement_percent.median()
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.step(margins, survival, where="post", color=GREEN, linewidth=2.5)
    ax.axvline(cutoff, color=PURPLE, linestyle="--", linewidth=2,
               label=f"Confidence cutoff = {cutoff:g}")
    ax.text(.96, .96,
            f"{overall:.1f}% of disagreement events pass\n"
            f"Median across pairs = {pair_median:.1f}%",
            transform=ax.transAxes, ha="right", va="top",
            bbox={"facecolor": "white", "edgecolor": ".75", "alpha": .9})
    ax.set(xlim=(0, 1), ylim=(0, 100),
           xlabel="Minimum Normalized Distance from Either Decision Boundary",
           ylabel="Disagreements with Both Margins at Least This Large (%)",
           title="How Often Are Detectors Confidently Opposed?")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)


def build_plot(labels_dir: Path, out_dir: Path, confidence_cutoff: float = .5) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs, events = calculate(load_scored_labels(labels_dir), confidence_cutoff)
    pairs.to_csv(out_dir / "2d_confident_pair_disagreement.csv", index=False)
    events.to_csv(out_dir / "2d_confident_disagreement_events.csv", index=False)
    plot(events, pairs, confidence_cutoff, out_dir / "2d_confident_pair_disagreement.png")
    rate = 100 * np.mean(events.minimum_normalized_margin >= confidence_cutoff)
    print(f"2d: {rate:.1f}% of {len(events):,} disagreement events have both detectors "
          f"at least {confidence_cutoff:g} normalized units from their thresholds")
    print("Excluded OpenAI (no public category thresholds) and Llama Guard "
          "(no continuous score in saved labels).")


def main() -> None:
    args = parse_args()
    build_plot(args.labels_dir, args.out_dir, args.confidence_cutoff)


if __name__ == "__main__":
    main()
