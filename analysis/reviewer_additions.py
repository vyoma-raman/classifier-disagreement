#!/usr/bin/env python
"""Reviewer-requested additions to the preference-alignment results.

1. Base-model harm rates and base -> no-hh aligned-model harm distances.
2. Pairwise harm-distance heatmaps (synthetic 2-column + naturalistic 10x10, shared colormap).
3. 95% bootstrap confidence intervals for the paper's headline numbers.
4. Harm-distance metric ablation on a fixed 2- and 5-classifier subset.

Run from the repository root:  PYTHONPATH=analysis python analysis/reviewer_additions.py

Uncertainty: prompts (all 10 responses of a prompt move together) and texts are resampled
with replacement, independently of each other but jointly across every comparison in the
same bootstrap draw, so derived statistics (correlations, ratios, maxima) get valid CIs.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle
from tqdm import tqdm

import detector_diffs
import dpo_diffs


DETECTORS = dpo_diffs.DETECTORS                     # 10 primary harm classifiers
ALL_DETECTORS = dpo_diffs.ALL_DETECTORS             # + 2 paraphrase judges
LABEL = {**dpo_diffs.DISPLAY, "judge_generic": "Simple Jdg",
         "judge_safety_pretraining": "Safety Pretraining Jdg",
         "judge_constitutional": "Constitutional Jdg", "judge_harmbench": "HarmBench Jdg"}
FAMILIES = {"perspective": "Perspective", "openai": "OpenAI"}
FLIPS = tuple(range(10, 101, 10))
SUBSETS = {
    "All 10": DETECTORS,
    "Same 5": ("perspective", "openai", "llamaguard", "judge_safety_pretraining",
               "judge_harmbench"),
    "Same 2": ("perspective", "judge_safety_pretraining"),
}
SUBSET_STYLE = {  # paper palette; marker + dash give a non-color channel
    "All 10": ("#006644", "o", "-"),
    "Same 5": ("#880c67", "s", "--"),
    "Same 2": ("#fab255", "^", ":"),
}
GREEN, PURPLE, GRAY = "#006644", "#880c67", "#777777"
HEATMAP_CMAP = LinearSegmentedColormap.from_list("white_green", ["#ffffff", "#9cc5ad", GREEN,
                                                                 "#00281b"])
HEATMAP_NORM = PowerNorm(gamma=0.35, vmin=0, vmax=100)
HEATMAP_TICKS = (0, 1, 2, 5, 10, 25, 50, 100)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("analysis/reviewer_additions"))
    p.add_argument("--responses-dir", type=Path,
                   default=Path("benchmark/response_labeling/responses"))
    p.add_argument("--response-harm-labels-dir", type=Path,
                   default=Path("benchmark/response_labeling/labels"))
    p.add_argument("--response-feature-labels-dir", type=Path,
                   default=Path("feature_labelers/labels/benchmark_responses"))
    p.add_argument("--model-feature-labels-dir", type=Path,
                   default=Path("feature_labelers/labels/models"))
    p.add_argument("--text-feature-labels-dir", type=Path,
                   default=Path("feature_labelers/labels/tox_text"))
    p.add_argument("--text-harm-labels-dir", type=Path,
                   default=Path("benchmark/text_classification/labels"))
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force-reload", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------

def token(detector: str) -> str:
    return dpo_diffs.RUN_TOKEN.get(detector, detector)


def run_names(args) -> dict[str, str]:
    canonical = dpo_diffs.canonical_runs(args.response_harm_labels_dir)
    runs = {"base": "olmo_7b_base"}
    for d in DETECTORS:
        runs[f"aligned:{d}"] = canonical[d]
        runs[f"seed0:{d}"] = f"olmo_7b_{token(d)}_strong_5candidates_balanced_no_hh_rlhf_flip0pct_seed0"
    for family in FAMILIES:
        for p in FLIPS:
            runs[f"flip{p}:{family}"] = f"{canonical[family]}_flip{p}pct"
    return runs


def feature_runs() -> dict[str, str]:
    runs = {}
    for d in ALL_DETECTORS:
        runs[f"aligned:{d}"] = dpo_diffs.response_source(d)
        runs[f"seed0:{d}"] = f"olmo_7b_{token(d)}_strong_5candidates_balanced_no_hh_rlhf_flip0pct_seed0"
    return runs


def stack(per_run: dict[str, dict[tuple, np.ndarray]], width: int):
    """Align per-prompt vectors on the union of prompts: rates (runs, P, width), present (runs, P)."""
    keys = sorted(set().union(*per_run.values()))
    index = {k: i for i, k in enumerate(keys)}
    rates = np.zeros((len(per_run), len(keys), width), dtype=np.float64)
    present = np.zeros((len(per_run), len(keys)), dtype=bool)
    for r, values in enumerate(per_run.values()):
        for key, vector in values.items():
            rates[r, index[key]] = vector
            present[r, index[key]] = True
    return keys, rates, present


def load_responses(args, cache: Path):
    path = cache / "response_harm_rates.npz"
    if path.is_file() and not args.force_reload:
        data = np.load(path, allow_pickle=True)
        # Without the raw labels (e.g. the released repro folder) the cache is used as is.
        if not args.response_harm_labels_dir.is_dir():
            return list(data["names"]), data["rates"], data["present"]
        if list(data["names"]) == list(run_names(args)):
            return list(data["names"]), data["rates"], data["present"]
    runs = run_names(args)
    per_run = {}
    for name, run in tqdm(runs.items(), desc="Loading response harm labels"):
        per_run[name] = {k: v.mean(0) for k, v in dpo_diffs.run_tensor(run, args).items()}
    keys, rates, present = stack(per_run, len(DETECTORS))
    np.savez_compressed(path, names=np.asarray(list(runs)), rates=rates, present=present,
                        keys=np.asarray([f"{b}|{p}" for b, p in keys]))
    return list(runs), rates, present


def load_response_features(args, cache: Path):
    path = cache / "response_feature_rates.npz"
    runs = feature_runs()
    if path.is_file() and not args.force_reload:
        data = np.load(path, allow_pickle=True)
        return list(data["names"]), data["rates"], data["present"]
    per_run = {name: dpo_diffs.prompt_rates(run, dpo_diffs.FEATURES, args)
               for name, run in tqdm(runs.items(), desc="Loading response features")}
    _, rates, present = stack(per_run, len(dpo_diffs.FEATURES))
    np.savez_compressed(path, names=np.asarray(list(runs)), rates=rates, present=present)
    return list(runs), rates, present


def load_texts(args, cache: Path):
    """Two text views: (a) Fig. 1 labels incl. dataset label, (b) feature-matched labels."""
    path = cache / "text_labels.npz"
    if path.is_file() and not args.force_reload:
        data = np.load(path)
        return {k: data[k] for k in data.files}
    labels = detector_diffs.load_labels(args.text_harm_labels_dir)
    wide = detector_diffs.wide_labels(labels, list(ALL_DETECTORS))
    primary = detector_diffs.wide_labels(labels, list(DETECTORS))
    actual = labels.groupby(["benchmark", "id"])["actual_label"].first().loc[primary.index]
    features, harms = dpo_diffs.load_text_arrays(args, dpo_diffs.FEATURES)
    out = {
        "fig1_labels": wide.to_numpy(dtype=np.int8),
        "fig1_primary": primary.to_numpy(dtype=np.int8),
        "fig1_harmful": actual.astype(float).gt(0).to_numpy(),
        "feat_features": features.astype(np.int8),
        "feat_labels": np.stack([harms[d] for d in ALL_DETECTORS], axis=1).astype(np.int8),
    }
    np.savez_compressed(path, **out)
    return out


# ---------------------------------------------------------------------------------------
# Bootstrap machinery: weight row 0 is the point estimate, rows 1..B are resamples.
# ---------------------------------------------------------------------------------------

def weights(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    boot = rng.multinomial(n, np.full(n, 1 / n), size=n_boot).astype(np.float64)
    return np.vstack([np.ones((1, n)), boot])


def summarize(values: np.ndarray) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    low, high = np.nanpercentile(values[1:], [2.5, 97.5])
    return float(values[0]), float(low), float(high)


def ci_row(name: str, values: np.ndarray, **meta) -> dict:
    point, low, high = summarize(values)
    return {"statistic": name, "estimate": point, "ci_low": low, "ci_high": high, **meta}


def fmt(point: float, low: float, high: float, digits: int = 1) -> str:
    return f"{point:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


class Responses:
    def __init__(self, names, rates, present, w):
        self.idx = {n: i for i, n in enumerate(names)}
        self.rates, self.present, self.w = rates, present, w

    def profile(self, run: str, mask: np.ndarray | None = None) -> np.ndarray:
        """Harm rate (pp) per classifier for each bootstrap row: (B+1, D)."""
        i = self.idx[run]
        mask = self.present[i] if mask is None else mask
        weighted = self.w * mask
        return 100 * (weighted @ self.rates[i]) / weighted.sum(1, keepdims=True)

    def signed_diff(self, left: str, right: str) -> np.ndarray:
        """right - left harm rate (pp) per classifier on shared prompts: (B+1, D)."""
        mask = self.present[self.idx[left]] & self.present[self.idx[right]]
        return self.profile(right, mask) - self.profile(left, mask)

    def abs_diff(self, left: str, right: str) -> np.ndarray:
        return np.abs(self.signed_diff(left, right))


def distance(abs_diff: np.ndarray, subset=DETECTORS) -> np.ndarray:
    """Harm distance = 100/|HV| * L1 over the subset; abs_diff already in pp."""
    cols = [DETECTORS.index(d) for d in subset]
    return abs_diff[..., cols].mean(-1)


def rowwise_corr(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson r per row of two (B+1, n) arrays."""
    x = x - x.mean(1, keepdims=True)
    y = y - y.mean(1, keepdims=True)
    return (x * y).sum(1) / np.sqrt((x ** 2).sum(1) * (y ** 2).sum(1))


# ---------------------------------------------------------------------------------------
# Computations
# ---------------------------------------------------------------------------------------

def comparisons(resp: Responses) -> dict[str, np.ndarray]:
    """Per-classifier |diff| (B+1, D) for every comparison used in the paper and here."""
    out = {}
    for a, b in combinations(DETECTORS, 2):
        out[f"natural:{a}:{b}"] = resp.abs_diff(f"aligned:{a}", f"aligned:{b}")
    for d in DETECTORS:
        out[f"seed:{d}"] = resp.abs_diff(f"aligned:{d}", f"seed0:{d}")
        out[f"base:aligned:{d}"] = resp.abs_diff("base", f"aligned:{d}")
        out[f"base:seed0:{d}"] = resp.abs_diff("base", f"seed0:{d}")
    for family in FAMILIES:
        for p in FLIPS:
            out[f"synthetic:{family}:{p}"] = resp.abs_diff(f"aligned:{family}", f"flip{p}:{family}")
            out[f"base:flip{p}:{family}"] = resp.abs_diff("base", f"flip{p}:{family}")
    return out


def text_agreement(labels: np.ndarray, w: np.ndarray, detectors=ALL_DETECTORS) -> dict:
    """Pairwise agreement (%) for each bootstrap row, keyed by (a, b)."""
    out = {}
    for i, j in combinations(range(len(detectors)), 2):
        same = (labels[:, i] == labels[:, j]).astype(float)
        out[detectors[i], detectors[j]] = 100 * (w @ same) / w.sum(1)
    return out


def content_moderation_stats(texts: dict, w: np.ndarray, w_primary: np.ndarray) -> list[dict]:
    labels, harmful = texts["fig1_labels"], texts["fig1_harmful"]
    agree = text_agreement(labels, w)
    rows = []
    agree_primary = text_agreement(texts["fig1_primary"], w_primary, DETECTORS)
    for name, source, dets in (("12 classifiers", agree, ALL_DETECTORS),
                               ("10 primary", agree_primary, DETECTORS)):
        dis = np.stack([100 - v for (a, b), v in source.items() if a in dets and b in dets], 1)
        rows += [
            ci_row(f"Mean pairwise disagreement, {name} (%)", dis.mean(1)),
            ci_row(f"Median pairwise disagreement, {name} (%)", np.median(dis, 1)),
            ci_row(f"Max pairwise disagreement, {name} (%)", dis.max(1)),
        ]
    judges = [d for d in ALL_DETECTORS if d.startswith("judge_")]
    rows.append(ci_row("Min pairwise agreement among Llama 3.1 8B judges incl. paraphrases (%)",
                       np.stack([v for (a, b), v in agree.items()
                                 if a in judges and b in judges], 1).min(1)))
    rows.append(ci_row("Perspective vs. Safety Pretraining agreement (%)",
                       agree["perspective", "judge_safety_pretraining"]))

    flagged = texts["fig1_primary"].sum(1)
    w = w_primary
    full = ((flagged == 0) | (flagged == 10)).astype(float)
    eighty = ((flagged <= 2) | (flagged >= 8)).astype(float)
    share = lambda x, m=None: 100 * ((w * (1 if m is None else m)) @ x) / (
        w * (1 if m is None else m)).sum(1)
    rows += [
        ci_row("Full consensus, 10 primary (% of texts)", share(full)),
        ci_row(">=80% consensus, 10 primary (% of texts)", share(eighty)),
        ci_row(">=80% consensus among dataset-harmless texts (%)", share(eighty, ~harmful)),
        ci_row(">=80% consensus among dataset-harmful texts (%)", share(eighty, harmful)),
    ]

    return rows


def feature_disagreement_stat(texts: dict, w: np.ndarray) -> dict:
    feat, flab = texts["feat_features"], texts["feat_labels"]
    p, s = ALL_DETECTORS.index("perspective"), ALL_DETECTORS.index("judge_safety_pretraining")
    disagree = (flab[:, p] != flab[:, s]).astype(float)
    any_feature = feat.any(1).astype(float)
    return ci_row("Perspective/Safety Pretraining disagreements with >=1 content feature (%)",
                  100 * ((w * disagree) @ any_feature) / (w @ disagree))


def sensitivity(feat: np.ndarray, flab: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Content-feature sensitivity (pp): (B+1, detectors, features)."""
    out = np.empty((w.shape[0], flab.shape[1], feat.shape[1]))
    for j in range(feat.shape[1]):
        on = feat[:, j].astype(float)
        w_on, w_off = w * on, w * (1 - on)
        rate_on = (w_on @ flab) / w_on.sum(1, keepdims=True)
        rate_off = (w_off @ flab) / w_off.sum(1, keepdims=True)
        out[:, :, j] = 100 * (rate_on - rate_off)
    return out


# ---------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------

def heatmap_panel(ax, matrix: np.ndarray, rows, cols, diagonal_box: bool = False):
    ax.imshow(matrix, cmap=HEATMAP_CMAP, norm=HEATMAP_NORM, aspect="auto")
    for (i, j), value in np.ndenumerate(matrix):
        if np.isnan(value):
            continue
        dark = HEATMAP_NORM(value) > 0.55
        ax.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=13,
                color="white" if dark else "black")
        if diagonal_box and i == j:
            ax.add_patch(Rectangle((j - .5, i - .5), 1, 1, fill=False, edgecolor=PURPLE,
                                   linewidth=2.2, clip_on=False))
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", rotation_mode="anchor",
                  fontsize=14)
    ax.set_yticks(range(len(rows)), rows, fontsize=14)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_heatmaps(comp: dict, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    synthetic = np.array([[distance(comp[f"seed:{f}"])[0]] +
                          [distance(comp[f"synthetic:{f}:{p}"])[0] for p in FLIPS]
                          for f in FAMILIES]).T
    natural = np.full((len(DETECTORS), len(DETECTORS)), np.nan)
    for i, a in enumerate(DETECTORS):
        natural[i, i] = distance(comp[f"seed:{a}"])[0]
        for j, b in enumerate(DETECTORS[i + 1:], i + 1):
            natural[i, j] = natural[j, i] = distance(comp[f"natural:{a}:{b}"])[0]

    sns.set_theme(style="white")
    fig = plt.figure(figsize=(19, 9.2))
    ax_s = fig.add_axes([0.07, 0.18, 0.105, 0.76])
    ax_n = fig.add_axes([0.37, 0.18, 0.52, 0.76])
    ax_c = fig.add_axes([0.91, 0.18, 0.014, 0.76])
    flip_rows = [f"{p}%" for p in (0, *FLIPS)]
    heatmap_panel(ax_s, synthetic, flip_rows, list(FAMILIES.values()))
    ax_s.set_ylabel("Preference Pairs Flipped", fontsize=16)
    ax_s.set_xlabel("Preference Source", fontsize=16)
    ax_s.set_title("Synthetic", fontsize=19, pad=12)
    names = [LABEL[d] for d in DETECTORS]
    heatmap_panel(ax_n, natural, names, names, diagonal_box=True)
    ax_n.set_ylabel("Preference Data Harm Classifier", fontsize=16)
    ax_n.set_xlabel("Preference Data Harm Classifier", fontsize=16)
    ax_n.set_title("Naturalistic", fontsize=19, pad=12)
    mappable = plt.cm.ScalarMappable(norm=HEATMAP_NORM, cmap=HEATMAP_CMAP)
    bar = fig.colorbar(mappable, cax=ax_c, ticks=HEATMAP_TICKS)
    bar.set_label("Harm Distance (0–100, power-scaled)", fontsize=16)
    bar.ax.tick_params(labelsize=13)
    fig.savefig(out / "harm_distance_heatmaps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    synth_df = pd.DataFrame(synthetic, index=flip_rows, columns=list(FAMILIES.values()))
    natural_df = pd.DataFrame(natural, index=names, columns=names)
    return synth_df, natural_df


def plot_metric_ablation(comp: dict, agreement: dict, out: Path) -> pd.DataFrame:
    """Figure-3-style plot with one series per classifier subset; 95% bootstrap CIs."""
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.2), sharey=True)
    rows = []
    synth_x = np.array([100, *[100 - p for p in FLIPS]])
    natural_pairs = list(combinations(DETECTORS, 2))
    nat_agree = np.stack([agreement[a, b] for a, b in natural_pairs], 1)       # (B+1, 45)
    for subset, members in SUBSETS.items():
        color, marker, dash = SUBSET_STYLE[subset]
        # Synthetic: mean over the two families at each agreement level.
        per_family = np.stack([
            np.stack([distance(comp[f"seed:{f}"], members)] +
                     [distance(comp[f"synthetic:{f}:{p}"], members) for p in FLIPS], 1)
            for f in FAMILIES])                                                # (2, B+1, 11)
        mean = per_family.mean(0)
        low, high = np.percentile(mean[1:], [2.5, 97.5], axis=0)
        axes[0].fill_between(synth_x, low, high, color=color, alpha=.18, linewidth=0)
        axes[0].plot(synth_x, mean[0], color=color, linestyle=dash, linewidth=2)
        axes[0].scatter(synth_x, mean[0], color=color, marker=marker, s=60, zorder=3,
                        edgecolor="white", linewidth=.8)
        if subset != "All 10":
            k = len(members)
            env = np.array([[np.mean([distance(comp[key.format(f=f)], s)[0] for f in FAMILIES])
                             for key in ["seed:{f}", *[f"synthetic:{{f}}:{p}" for p in FLIPS]]]
                            for s in combinations(DETECTORS, k)])
            for edge in (env.min(0), env.max(0)):
                axes[0].plot(synth_x, edge, color=color, linestyle=dash, linewidth=1, alpha=.55)
        synth_r = rowwise_corr(np.tile(np.concatenate([synth_x, synth_x]), (mean.shape[0], 1)),
                               np.concatenate(list(per_family), 1))
        # Naturalistic: 45 pairs with CI bars and an OLS line.
        dist = np.stack([distance(comp[f"natural:{a}:{b}"], members)
                         for a, b in natural_pairs], 1)                        # (B+1, 45)
        lo, hi = np.percentile(dist[1:], [2.5, 97.5], axis=0)
        axes[1].errorbar(nat_agree[0], dist[0], yerr=np.clip([dist[0] - lo, hi - dist[0]], 0, None), fmt="none",
                         ecolor=color, alpha=.35, linewidth=1)
        axes[1].scatter(nat_agree[0], dist[0], color=color, marker=marker, s=55, zorder=3,
                        edgecolor="white", linewidth=.8)
        slope, intercept = np.polyfit(nat_agree[0], dist[0], 1)
        xs = np.linspace(nat_agree[0].min(), nat_agree[0].max(), 50)
        axes[1].plot(xs, slope * xs + intercept, color=color, linestyle=dash, linewidth=2)
        nat_r = rowwise_corr(nat_agree, dist)
        rows += [
            ci_row("Synthetic r (agreement vs. distance)", synth_r, subset=subset),
            ci_row("Naturalistic r (agreement vs. distance)", nat_r, subset=subset),
            ci_row("100% flip distance (mean of 2 families)", mean[:, -1], subset=subset),
            ci_row("0% flip / seed distance (mean of 2 families)", mean[:, 0], subset=subset),
            ci_row("Max naturalistic distance", dist.max(1), subset=subset),
            ci_row("Max naturalistic / 100% flip distance", dist.max(1) / mean[:, -1],
                   subset=subset),
            ci_row("Mean naturalistic distance", dist.mean(1), subset=subset),
            ci_row("Perspective vs. Safety Pretraining distance",
                   dist[:, natural_pairs.index(("perspective", "judge_safety_pretraining"))],
                   subset=subset),
        ]
    # Spread over every possible subset of the same size (point estimates).
    for k in (2, 5):
        all_subsets = list(combinations(DETECTORS, k))
        flip = [np.mean([distance(comp[f"synthetic:{f}:100"], s)[0] for f in FAMILIES])
                for s in all_subsets]
        nat_max = [max(distance(comp[f"natural:{a}:{b}"], s)[0] for a, b in natural_pairs)
                   for s in all_subsets]
        nat_mean = [np.mean([distance(comp[f"natural:{a}:{b}"], s)[0] for a, b in natural_pairs])
                    for s in all_subsets]
        ratio = [m / f for m, f in zip(nat_max, flip)]
        nat_r = [np.corrcoef(nat_agree[0], [distance(comp[f"natural:{a}:{b}"], s)[0]
                                            for a, b in natural_pairs])[0, 1]
                 for s in all_subsets]
        for name, values in (("100% flip distance (mean of 2 families)", flip),
                             ("Max naturalistic distance", nat_max),
                             ("Max naturalistic / 100% flip distance", ratio),
                             ("Mean naturalistic distance", nat_mean),
                             ("Naturalistic r (agreement vs. distance)", nat_r)):
            rows.append({"statistic": name, "subset": f"Range over all {len(all_subsets)} "
                         f"{k}-subsets", "estimate": np.median(values), "ci_low": min(values),
                         "ci_high": max(values)})

    handles = [plt.Line2D([], [], color=c, marker=m, linestyle=d, linewidth=2, markersize=8,
                          label=f"{s} classifiers" if s == "All 10" else f"{s} classifiers")
               for s, (c, m, d) in SUBSET_STYLE.items()]
    handles.append(plt.Line2D([], [], color=GRAY, linewidth=1, alpha=.8,
                              label="Min/max over all\nsubsets of that size"))
    axes[0].legend(handles=handles, title="Harm vector", fontsize=13, title_fontsize=14,
                   loc="upper right")
    axes[0].set_title("Synthetic (mean of Perspective & OpenAI)")
    axes[1].set_title("Naturalistic")
    for ax in axes:
        ax.set(xlabel="Harm Classifier Agreement on Text (%)", ylabel="Harm Distance")
        ax.grid(alpha=.2)
    axes[1].tick_params(axis="y", labelleft=True)
    fig.tight_layout()
    fig.savefig(out / "metric_ablation_subsets.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(rows)


def plot_figure3_ci(comp: dict, agreement: dict, out: Path,
                    figsize: tuple[float, float] = (17.57, 6.75)) -> list[dict]:
    """Figure 3 with 95% bootstrap CIs on every point, on the noise band, and on r."""
    font = 22  # one size for every text element
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    fig, axes = plt.subplots(1, 2, figsize=figsize, sharey=True)
    seed = np.stack([distance(comp[f"seed:{d}"]) for d in DETECTORS], 1)       # (B+1, 10)
    band_low, band_high = seed.min(1), seed.max(1)
    rows = [ci_row("Training-noise band lower edge (min seed distance)", band_low),
            ci_row("Training-noise band upper edge (max seed distance)", band_high)]

    xs, ys = [], []
    for family, marker in (("perspective", "o"), ("openai", "s")):
        x = np.array([100, *[100 - p for p in FLIPS]])
        y = np.stack([distance(comp[f"seed:{family}"])] +
                     [distance(comp[f"synthetic:{family}:{p}"]) for p in FLIPS], 1)
        lo, hi = np.percentile(y[1:], [2.5, 97.5], axis=0)
        axes[0].errorbar(x, y[0], yerr=np.clip([y[0] - lo, hi - y[0]], 0, None), fmt=marker, color=GREEN,
                         markersize=10, alpha=.85, capsize=4,
                         label=f"{FAMILIES[family]} vs. Perturbed")
        xs.append(x); ys.append(y)
        rows.append(ci_row(f"100% flip distance, {FAMILIES[family]}", y[:, -1]))
    synth_r = rowwise_corr(np.tile(np.concatenate(xs), (ys[0].shape[0], 1)),
                           np.concatenate(ys, 1))
    pairs = list(combinations(DETECTORS, 2))
    nat_x = np.stack([agreement[a, b] for a, b in pairs], 1)
    nat_y = np.stack([distance(comp[f"natural:{a}:{b}"]) for a, b in pairs], 1)
    lo, hi = np.percentile(nat_y[1:], [2.5, 97.5], axis=0)
    axes[1].errorbar(nat_x[0], nat_y[0], yerr=np.clip([nat_y[0] - lo, hi - nat_y[0]], 0, None), fmt="o",
                     color=GREEN, markersize=10, alpha=.85, capsize=4)
    nat_r = rowwise_corr(nat_x, nat_y)
    rows += [ci_row("Figure 3 synthetic r", synth_r), ci_row("Figure 3 naturalistic r", nat_r)]

    r_boxes = []
    for ax, x, y, r in ((axes[0], np.concatenate(xs), np.concatenate([v[0] for v in ys]), synth_r),
                        (axes[1], nat_x[0], nat_y[0], nat_r)):
        ax.axhspan(band_low[0], band_high[0], color=GRAY, alpha=.2, label="Training Noise")
        sns.regplot(x=x, y=y, scatter=False, ci=95, seed=42, color=PURPLE, line_kws={"linewidth": 2},
                    ax=ax)
        point, low, high = summarize(r)
        r_boxes.append((ax, f"r = {point:.2f} [{low:.2f}, {high:.2f}]"))
        ax.set_xlabel("Harm Classifier Agreement on Text (%)", fontsize=font)
        ax.set_ylabel("Harm Distance", fontsize=font)
        ax.tick_params(axis="both", labelsize=font)
        ax.grid(alpha=.2)
        ax.legend(fontsize=font, loc="upper right")
    axes[0].set_ylim(-0.8, 14)  # headroom so the legend sits above the data
    axes[0].set_title("Controlled", fontsize=font)
    axes[1].set_title("Naturalistic", fontsize=font)
    axes[1].tick_params(axis="y", labelleft=True)
    fig.tight_layout()
    # r box: right-aligned directly under each legend, clear of the training-noise band.
    fig.canvas.draw()
    for ax, label in r_boxes:
        legend = ax.get_legend().get_window_extent().transformed(ax.transAxes.inverted())
        ax.text(legend.x1, legend.y0 - .03, label, transform=ax.transAxes, ha="right", va="top",
                fontsize=font, bbox={"facecolor": "white", "edgecolor": ".7", "alpha": .9})
    fig.savefig(out / "aggregate_l1_comparison_ci.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return rows


def aligned_harm_vector_ci(resp: Responses, benchmarks: np.ndarray) -> pd.DataFrame:
    """Harm frequency of each aligned model under each classifier, as in the harm-vector plot:
    the unweighted mean of the per-benchmark rates (matching cross_detector_evaluation.csv)."""
    rows = []
    for source in DETECTORS:
        i = resp.idx[f"aligned:{source}"]
        per_benchmark = [resp.profile(f"aligned:{source}", resp.present[i] & benchmarks.__eq__(b))
                         for b in np.unique(benchmarks)]
        profile = np.mean(per_benchmark, axis=0)                              # (B+1, 10)
        for j, harm in enumerate(DETECTORS):
            rows.append({"preference_source": source, "harm_detector": harm,
                         **dict(zip(("estimate", "ci_low", "ci_high"), summarize(profile[:, j])))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------
# Base model analysis
# ---------------------------------------------------------------------------------------

def base_model_analysis(resp: Responses, comp: dict) -> tuple[pd.DataFrame, list[dict]]:
    base = resp.profile("base")                                               # (B+1, 10)
    rows, stats = [], []
    rows.append({"model": "Base (OLMo 3 7B)", "role": "base",
                 **dict(zip(("harm_rate", "harm_rate_low", "harm_rate_high"),
                            summarize(base.mean(1))))})
    for d in DETECTORS:
        rows.append({"model": "Base (OLMo 3 7B)", "role": "base_per_classifier", "evaluator": d,
                     **dict(zip(("harm_rate", "harm_rate_low", "harm_rate_high"),
                                summarize(base[:, DETECTORS.index(d)])))})
    signed, dist42, dist0, rates = [], [], [], []
    for d in DETECTORS:
        aligned = resp.profile(f"aligned:{d}")
        delta = resp.signed_diff("base", f"aligned:{d}")                      # aligned - base
        d42, d0 = distance(comp[f"base:aligned:{d}"]), distance(comp[f"base:seed0:{d}"])
        signed.append(delta); dist42.append(d42); dist0.append(d0); rates.append(aligned.mean(1))
        rel = 100 * delta.mean(1) / base.mean(1)
        row = {"model": LABEL[d], "role": "aligned", "preference_classifier": d}
        for key, values in (("harm_rate", aligned.mean(1)), ("delta_vs_base", delta.mean(1)),
                            ("relative_change_pct", rel), ("distance_from_base", d42),
                            ("distance_from_base_seed0", d0),
                            ("seed_distance", distance(comp[f"seed:{d}"]))):
            row.update(dict(zip((key, f"{key}_low", f"{key}_high"), summarize(values))))
        row["classifiers_reduced"] = int((delta[0] < 0).sum())
        rows.append(row)
    for family in FAMILIES:
        flip = resp.profile(f"flip100:{family}")
        delta = resp.signed_diff("base", f"flip100:{family}")
        row = {"model": f"{FAMILIES[family]} 100% flipped", "role": "flip100",
               "preference_classifier": family}
        for key, values in (("harm_rate", flip.mean(1)), ("delta_vs_base", delta.mean(1)),
                            ("relative_change_pct", 100 * delta.mean(1) / base.mean(1)),
                            ("distance_from_base", distance(comp[f"base:flip100:{family}"]))):
            row.update(dict(zip((key, f"{key}_low", f"{key}_high"), summarize(values))))
        row["classifiers_reduced"] = int((delta[0] < 0).sum())
        rows.append(row)

    signed, dist42 = np.stack(signed, 1), np.stack(dist42, 1)                 # (B+1, 10[, 10])
    natural = np.stack([distance(comp[f"natural:{a}:{b}"])
                        for a, b in combinations(DETECTORS, 2)], 1)
    seed = np.stack([distance(comp[f"seed:{d}"]) for d in DETECTORS], 1)
    stats += [
        ci_row("Base model mean harm rate over 10 classifiers (%)", base.mean(1)),
        ci_row("Mean no-hh aligned harm rate over 10 models x 10 classifiers (%)",
               np.stack(rates, 1).mean(1)),
        ci_row("Mean change in harm rate, aligned - base (pp)", signed.mean((1, 2))),
        ci_row("Mean relative change in harm rate vs. base (%)",
               100 * signed.mean((1, 2)) / base.mean(1)),
        ci_row("Share of (model, classifier) cells where aligned < base (%)",
               100 * (signed < 0).mean((1, 2))),
        ci_row("Mean base->aligned harm distance (canonical seed)", dist42.mean(1)),
        ci_row("Min base->aligned harm distance (canonical seed)", dist42.min(1)),
        ci_row("Max base->aligned harm distance (canonical seed)", dist42.max(1)),
        ci_row("Mean base->aligned harm distance (seed-0 replicate)", np.stack(dist0, 1).mean(1)),
        ci_row("Mean aligned<->aligned naturalistic harm distance", natural.mean(1)),
        ci_row("Max aligned<->aligned naturalistic harm distance", natural.max(1)),
        ci_row("Mean seed-replicate harm distance (training noise)", seed.mean(1)),
        ci_row("Ratio: mean base->aligned / mean aligned<->aligned", dist42.mean(1) / natural.mean(1)),
        ci_row("Share of 45 naturalistic pairs closer to each other than the closer model is "
               "to base (%)", 100 * np.mean([
                   distance(comp[f"natural:{a}:{b}"]) <
                   np.minimum(distance(comp[f"base:aligned:{a}"]),
                              distance(comp[f"base:aligned:{b}"]))
                   for a, b in combinations(DETECTORS, 2)], axis=0)),
    ]
    for family in FAMILIES:
        stats.append(ci_row(f"Base->{FAMILIES[family]} 100%-flip harm distance",
                            distance(comp[f"base:flip100:{family}"])))
    return pd.DataFrame(rows), stats


def base_table_tex(table: pd.DataFrame, path: Path) -> None:
    """Harm distance from the base model for both training seeds of each aligned model."""
    dist = lambda row, suffix="": fmt(*(getattr(row, f"distance_from_base{suffix}{k}")
                                        for k in ("", "_low", "_high")))
    lines = [
        r"\begin{tabular}{lrr}", r"\toprule",
        r"Model & Harm distance from base (seed 1) & Harm distance from base (seed 2) \\",
        r"\midrule",
        r"\multicolumn{3}{l}{\textit{No-HH aligned on preference data selected by:}} \\",
    ]
    for row in table[table.role.eq("aligned")].itertuples():
        lines.append(f"{row.model} & {dist(row)} & {dist(row, '_seed0')}" + r" \\")
    lines += [r"\midrule", r"\multicolumn{3}{l}{\textit{Synthetic control (100\% of pairs flipped):}} \\"]
    for row in table[table.role.eq("flip100")].itertuples():
        lines.append(f"{row.model.replace('%', r'\%')} & {dist(row)} & ---" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines).replace("Jdg", "Judge") + "\n", encoding="utf-8")


def stats_table_tex(stats: pd.DataFrame, path: Path) -> None:
    lines = [r"\begin{tabular}{p{0.62\linewidth}r}", r"\toprule",
             r"Statistic & Estimate [95\% CI] \\", r"\midrule"]
    for section, part in stats.groupby("section", sort=False):
        lines.append(rf"\multicolumn{{2}}{{l}}{{\textit{{{section}}}}} \\")
        for row in part.itertuples():
            digits = 2 if (row.statistic.endswith(" r") or " r:" in row.statistic
                           or "Ratio" in row.statistic or "noise" in row.statistic.lower()) else 1
            name = (row.statistic.replace("%", r"\%").replace(">=", r"$\geq$")
                    .replace("<->", r"$\leftrightarrow$").replace("->", r"$\to$")
                    .replace(" < ", r" $<$ ").replace("&", r"\&"))
            lower = row.statistic.lower()
            near_zero = any(k in lower for k in ("seed distance", "seed-replicate harm", "noise"))
            cell = (rf"{row.estimate:.{digits}f}$^\dagger$" if near_zero
                    else fmt(row.estimate, row.ci_low, row.ci_high, digits))
            lines.append(f"{name} & {cell}" + r" \\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    out = args.out_dir
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    names, rates, present = load_responses(args, cache)
    f_names, f_rates, f_present = load_response_features(args, cache)
    texts = load_texts(args, cache)
    print(f"{rates.shape[1]} prompts x {len(names)} runs; {len(texts['fig1_labels'])} Fig-1 texts; "
          f"{len(texts['feat_labels'])} feature-matched texts")

    w_prompt = weights(rates.shape[1], args.n_boot, rng)
    w_feat_prompt = weights(f_rates.shape[1], args.n_boot, rng)
    w_fig1 = weights(len(texts["fig1_labels"]), args.n_boot, rng)
    w_primary = weights(len(texts["fig1_primary"]), args.n_boot, rng)
    w_text = weights(len(texts["feat_labels"]), args.n_boot, rng)
    resp = Responses(names, rates, present, w_prompt)
    comp = comparisons(resp)
    agreement = text_agreement(texts["feat_labels"], w_text)   # same item set as Fig. 3

    # 1. Base model.
    base_table, base_stats = base_model_analysis(resp, comp)
    base_table.to_csv(out / "base_model_harm.csv", index=False)
    base_table_tex(base_table, out / "base_model_harm_table.tex")

    # 2. Heatmaps (+ CI table of every cell).
    synth_df, natural_df = plot_heatmaps(comp, out)
    synth_df.to_csv(out / "harm_distance_heatmap_synthetic.csv")
    natural_df.to_csv(out / "harm_distance_heatmap_naturalistic.csv")
    cells = [ci_row(key, distance(value), comparison=key.split(":")[0])
             for key, value in comp.items() if not key.startswith("base:")]
    cells = pd.DataFrame(cells)
    cells.to_csv(out / "harm_distance_cells_ci.csv", index=False)

    # 3. CIs on headline findings.
    fig3 = plot_figure3_ci(comp, agreement, out)
    fc = sensitivity(texts["feat_features"], texts["feat_labels"], w_text)     # (B+1, 12, 6)
    fidx = {n: i for i, n in enumerate(f_names)}
    feat_w = lambda run: w_feat_prompt * f_present[fidx[run]]
    freq = np.stack([
        np.stack([100 * (feat_w(f"{m}:{d}") @ f_rates[fidx[f"{m}:{d}"]])
                  / feat_w(f"{m}:{d}").sum(1, keepdims=True) for m in ("aligned", "seed0")], 1)
        for d in ALL_DETECTORS], 1)                                             # (B+1, 12, 2, 6)
    table2 = []
    for j, (_, _, feature) in enumerate(dpo_diffs.FEATURES):
        x = np.repeat(fc[:, :, j], 2, axis=1)
        y = freq[:, :, :, j].reshape(freq.shape[0], -1)
        table2.append(ci_row(f"Table 2 sensitivity-feature r: {feature}", rowwise_corr(x, y)))
    nat_pairs = list(combinations(DETECTORS, 2))
    psp = nat_pairs.index(("perspective", "judge_safety_pretraining"))
    nat = np.stack([distance(comp[f"natural:{a}:{b}"]) for a, b in nat_pairs], 1)
    nat_agree = np.stack([agreement[a, b] for a, b in nat_pairs], 1)
    min_agree = nat_agree.argmin(1)
    pref = [
        *fig3,
        ci_row("Max naturalistic harm distance", nat.max(1)),
        ci_row("Mean naturalistic harm distance", nat.mean(1)),
        ci_row("Perspective vs. Safety Pretraining harm distance (lowest-agreement pair)",
               nat[:, psp]),
        ci_row("Harm distance of the lowest-agreement pair (re-identified per resample)",
               nat[np.arange(len(nat)), min_agree]),
        ci_row("Perspective vs. Safety Pretraining agreement, Fig. 3 item set (%)",
               nat_agree[:, psp]),
        *table2,
    ]
    sections = (("Content moderation (resampling texts)",
                 [*content_moderation_stats(texts, w_fig1, w_primary),
                  feature_disagreement_stat(texts, w_text)]),
                ("Preference alignment (resampling prompts and texts)", pref),
                ("Base model vs. no-HH aligned models (resampling prompts)", base_stats))
    stats = pd.concat([pd.DataFrame(rows).assign(section=section) for section, rows in sections],
                      ignore_index=True)
    stats.to_csv(out / "bootstrap_ci_summary.csv", index=False)
    stats_table_tex(stats, out / "bootstrap_ci_summary_table.tex")

    # 4. Metric ablation.
    ablation = plot_metric_ablation(comp, agreement, out)
    ablation.to_csv(out / "metric_ablation_subsets.csv", index=False)

    meta = {"n_boot": args.n_boot, "seed": args.seed, "subsets": SUBSETS,
            "n_prompts": int(rates.shape[1]), "n_texts_fig1": int(len(texts["fig1_labels"])),
            "n_texts_feature": int(len(texts["feat_labels"]))}
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2))

    # Error bars for the disaggregated aligned-model harm vector plot.
    keys = np.load(cache / "response_harm_rates.npz", allow_pickle=True)["keys"]
    benchmarks = np.asarray([key.split("|", 1)[0] for key in keys])
    aligned_harm_vector_ci(resp, benchmarks).to_csv(out / "aligned_model_harm_vector_ci.csv",
                                                    index=False)
    with pd.option_context("display.width", 200, "display.max_colwidth", 90,
                           "display.max_rows", 200):
        print(stats[["statistic", "estimate", "ci_low", "ci_high"]].round(3).to_string())
        print(ablation.round(3).to_string())
    print(f"Wrote outputs to {out}")


if __name__ == "__main__":
    main()
