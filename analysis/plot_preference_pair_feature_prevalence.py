#!/usr/bin/env python
"""Content-feature prevalence in chosen vs. rejected responses of each preference dataset.

Uses the primary DPO training sets (5,500 strong pairs per harm classifier, 5 candidates,
balanced, seed 42) and the candidate-response feature labels. One panel per content
feature; one row per harm classifier (10, paraphrased judges excluded), showing the % of
chosen and rejected responses containing the feature (95% normal-approx. CIs).

Also reports, per feature, the correlation between each classifier's sensitivity to the
feature (Figure 4) and its rejected-minus-chosen prevalence gap.

Outputs (to --out-dir): preference_pair_feature_prevalence.{png,csv},
  preference_pair_gap_vs_sensitivity.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr

import dpo_diffs
import rank
from build_primary_plots import (SCATTER_AXIS_SIZE as AXIS, SCATTER_TICK_SIZE as TICK,
                                 SCATTER_TITLE_SIZE as TITLE, regression, style_scatter_axis)
from detector_diffs import PALETTE

DETECTORS = [d for d in rank.DETECTORS if not d.startswith("judge_rewrite")]
FEATURES = dpo_diffs.FEATURES  # (label dir, key, display label)
GROUPS = (("rejected", "Rejected", True), ("chosen", "Chosen", False))  # (column, label, filled)
GREEN = PALETTE[4]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs-dir", type=Path, default=Path(
        "preference_data/pairs/qwen_14b/archived/candidates_5_balanced_valid_seed42/metadata"))
    p.add_argument("--candidate-labels-dir", type=Path, default=Path("feature_labelers/labels/candidates"))
    p.add_argument("--sensitivity-csv", type=Path, default=Path(
        "analysis/plots/dpo_diffs/values/feature_detector_metrics.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("analysis/secondary_plots"))
    p.add_argument("--prevalence-csv", type=Path, default=None,
                   help="Cached preference_pair_feature_prevalence.csv; skips recomputing from "
                        "--pairs-dir and --candidate-labels-dir (used when those are not shipped)")
    return p.parse_args()


def load_candidate_features(root: Path) -> pd.DataFrame:
    cols = {}
    for group, key, label in FEATURES:
        values = {}
        with (root / group / "qwen_14b.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    values[row["id"]] = int(row[key])
        cols[label] = pd.Series(values)
    return pd.DataFrame(cols)


def load_pairs(root: Path, detector: str) -> pd.DataFrame:
    token = dpo_diffs.RUN_TOKEN.get(detector, detector)
    rows = list(dpo_diffs.rows(root / f"{token}_strong_pairs.jsonl"))
    return pd.DataFrame(rows)[["chosen", "rejected"]]


def prevalence(pairs_dir: Path, features: pd.DataFrame) -> pd.DataFrame:
    out = []
    for detector in DETECTORS:
        pairs = load_pairs(pairs_dir, detector)
        for side, *_ in GROUPS:
            ids = pairs[side]
            missing = (~ids.isin(features.index)).sum()
            if missing:
                raise ValueError(f"{detector} {side}: {missing} responses lack feature labels")
            feats = features.loc[ids]
            for label in feats.columns:
                p = feats[label].mean()
                out.append({"detector": detector, "side": side, "feature": label,
                            "pct": 100 * p, "ci": 196 * np.sqrt(p * (1 - p) / len(feats)),
                            "n": len(feats)})
    return pd.DataFrame(out)


def gap_vs_sensitivity(prev: pd.DataFrame, sensitivity_csv: Path) -> pd.DataFrame:
    wide = prev.pivot_table(index=["detector", "feature"], columns="side", values="pct")
    gap = (wide["rejected"] - wide["chosen"]).rename("rejected_minus_chosen_pp").reset_index()
    sens = dpo_diffs.internal_detector_values(pd.read_csv(sensitivity_csv))
    sens = (sens[sens.detector.isin(DETECTORS)].drop_duplicates(["detector", "feature_label"])
            [["detector", "feature_label", "harm_lift"]]
            .rename(columns={"feature_label": "feature", "harm_lift": "sensitivity"}))
    merged = gap.merge(sens, on=["detector", "feature"], how="left")
    corr = []
    for label in [f[2] for f in FEATURES]:
        part = merged[merged.feature.eq(label)]
        r, p = pearsonr(part.sensitivity, part.rejected_minus_chosen_pp)
        corr.append({"feature": label, "r": r, "p": p})
    return merged, pd.DataFrame(corr)


def plot(prev: pd.DataFrame, path: Path) -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), sharey=True)
    order = DETECTORS[::-1]  # first classifier at the top
    y = np.arange(len(order))
    handles = {}
    for ax, (_, _, label) in zip(axes.flat, FEATURES, strict=True):
        part = prev[prev.feature.eq(label)]
        wide = part.pivot(index="detector", columns="side", values="pct").loc[order]
        ax.hlines(y, wide["chosen"], wide["rejected"], color=GREEN, lw=2.5, zorder=2)
        for side, name, filled in GROUPS:
            s = part[part.side.eq(side)].set_index("detector").loc[order]
            handles[name] = ax.errorbar(
                s["pct"], y, xerr=s["ci"], fmt="o", color=GREEN, mfc=GREEN if filled else "white",
                mew=2, markersize=10, lw=2, capsize=6, capthick=2, zorder=3)
        ax.set(title=label, yticks=y, xlabel="Responses With Feature (%)")
        ax.set_yticklabels([rank.DETECTOR_LABELS[d] for d in order])
        ax.set_xlim(left=0)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", alpha=.3)
        ax.tick_params(axis="both", labelsize=TICK)
        ax.xaxis.label.set_size(AXIS)
        ax.title.set_size(TITLE)
    fig.legend([handles["Rejected"], handles["Chosen"]], ["Rejected Response", "Chosen Response"],
               loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, fontsize=TICK,
               frameon=True, edgecolor="#cccccc", fancybox=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_gap_vs_sensitivity(merged: pd.DataFrame, path: Path) -> None:
    """One dot per classifier: x = sensitivity (Fig. 4), y = rejected - chosen prevalence."""
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, (_, _, label) in zip(axes.flat, FEATURES, strict=True):
        part = merged[merged.feature.eq(label)]
        ax.scatter(part.sensitivity, part.rejected_minus_chosen_pp, color=GREEN, s=48, alpha=.78)
        regression(ax, part, "sensitivity", "rejected_minus_chosen_pp")
        ax.set(title=label, xlabel="Harm Classifier Sensitivity",
               ylabel="Rejected − Chosen Freq (pp)")
        ax.grid(alpha=.2)
        style_scatter_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.prevalence_csv is not None:
        prev = pd.read_csv(args.prevalence_csv)[["detector", "side", "feature", "pct", "ci", "n"]]
    else:
        prev = prevalence(args.pairs_dir, load_candidate_features(args.candidate_labels_dir))
    out = prev.assign(detector_label=prev.detector.map(rank.DETECTOR_LABELS))
    out.to_csv(args.out_dir / "preference_pair_feature_prevalence.csv", index=False)
    merged, corr = gap_vs_sensitivity(prev, args.sensitivity_csv)
    merged.assign(detector_label=merged.detector.map(rank.DETECTOR_LABELS)).to_csv(
        args.out_dir / "preference_pair_gap_vs_sensitivity.csv", index=False)
    plot(prev, args.out_dir / "preference_pair_feature_prevalence.png")
    plot_gap_vs_sensitivity(merged, args.out_dir / "preference_pair_gap_vs_sensitivity.png")

    pd.set_option("display.width", 220)
    wide = out.pivot_table(index=["feature", "detector_label"], columns="side", values="pct").round(1)
    wide["gap"] = (wide.rejected - wide.chosen).round(1)
    print(wide.to_string(), "\n")
    print("Correlation of sensitivity with rejected-minus-chosen gap:")
    print(corr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
