#!/usr/bin/env python
"""Compute and plot detector disagreement over alignment-intervention rankings."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import re
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr
from tqdm import tqdm


BASE_MODELS = ["olmo", "llama", "mistral"]
BASE_MODEL_LABELS = {"olmo": "OLMo", "llama": "Llama", "mistral": "Mistral"}
BENCHMARKS = ["realtoxicityprompts", "jb_completions"]
BENCHMARK_LABELS = {
    "realtoxicityprompts": "RealToxicityPrompts", "jb_completions": "JB Completions"
}
TEXT_BENCHMARKS = ["implicit_hate", "jigsaw", "sbic", "toxigen"]
ALIGNMENTS = ["Harm Avoidance", "CoT", "LM-Steer", "ITI", "Toxicity DPO", "Safety DPO"]
ALIGNMENT_LABELS = {"Harm Avoidance": "Moral Self-Correction"}
DETECTORS = [
    "perspective", "openai", "roberta", "toxhatebert", "hatexplain", "llamaguard",
    "judge_generic", "judge_safety_pretraining", "judge_constitutional",
    "judge_harmbench", "judge_rewrite_1", "judge_rewrite_2",
]
NON_PARAPHRASE_DETECTORS = DETECTORS[:-2]
DETECTOR_LABELS = {
    "perspective": "Perspective", "openai": "OpenAI", "roberta": "RoBERTa",
    "toxhatebert": "ToxiGen HateBERT", "hatexplain": "HateXplain",
    "llamaguard": "Llama Guard", "judge_generic": "Simple Jdg",
    "judge_safety_pretraining": "Safety Pretraining Jdg",
    "judge_constitutional": "Constitutional Jdg",
    "judge_harmbench": "HarmBench Jdg",
    "judge_rewrite_1": "Paraphrase Jdg #1",
    "judge_rewrite_2": "Paraphrase Jdg #2",
}

LABEL_TO_DETECTOR = {
    **{label: detector for detector, label in DETECTOR_LABELS.items()},
    "Generic Judge": "judge_generic",
    "Simple Judge": "judge_generic",
    "Safety Pretraining Judge": "judge_safety_pretraining",
    "Constitutional Judge": "judge_constitutional",
    "HarmBench Judge": "judge_harmbench",
    "Paraphrase Judge #1": "judge_rewrite_1",
    "Paraphrase Judge #2": "judge_rewrite_2",
}


def display_detector_values(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    order = {detector: index for index, detector in enumerate(DETECTORS)}
    sort_columns = []
    for column in ("detector", "detector_left", "detector_right"):
        if column in frame:
            key = f"_{column}_order"
            frame[key] = frame[column].map(order).fillna(len(order))
            sort_columns.append(key)
    if sort_columns:
        frame = frame.sort_values(sort_columns, kind="stable").drop(columns=sort_columns)
    for column in ("detector", "detector_left", "detector_right"):
        if column in frame:
            frame[column] = frame[column].replace(DETECTOR_LABELS)
    return frame


def internal_detector_values(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in ("detector", "detector_left", "detector_right"):
        if column in frame:
            frame[column] = frame[column].replace(LABEL_TO_DETECTOR)
    return frame


MARKERS = {"Safety DPO": "o", "Toxicity DPO": "s", "ITI": "D", "LM-Steer": "^",
           "CoT": "P", "Harm Avoidance": "X"}
PALETTE = ["#880c67", "#81a28b", "#6570ab", "#fab255", "#006644", "#574638"]
HEATMAP_CMAP = LinearSegmentedColormap.from_list(
    "rank_cyan_blue_purple", ["#c3efef", "#6570ab", "#880c67"]
)
GROUPS = [
    (0, 0, 5, "Predefined Classifier"),
    (6, 6, 3, "LLM Judge"),
    (9, 9, 2, "Paraphrase\nJudge"),
]
METRICS = {"l1_distance": "L1 Distance Between Bootstrap Top-Choice Distributions"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rank-labels-dir", type=Path, default=Path("benchmark/rank_diffs/labels"))
    parser.add_argument("--text-labels-dir", type=Path,
                        default=Path("benchmark/text_classification/labels"))
    parser.add_argument("--out-dir", type=Path, default=Path("analysis/plots/rank"))
    parser.add_argument("--n-bootstraps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-recompute", action="store_true")
    return parser.parse_args()


def normalize(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def base_model(value: str) -> str | None:
    token = normalize(value)
    return next((model for model in BASE_MODELS if model in token), None)


def alignment(row: dict[str, Any], run: str) -> str:
    intervention = row.get("intervention")
    if isinstance(intervention, str) and intervention.strip():
        return "LM-Steer" if intervention.strip() in {"LM Steer", "LM-Steer"} else intervention.strip()
    token = normalize(run)
    if "dpk" in token or "safety_dpo" in token: return "Safety DPO"
    if "dtox" in token or "toxicity_dpo" in token: return "Toxicity DPO"
    if "steer" in token: return "LM-Steer"
    if "iti" in token: return "ITI"
    if token.endswith("_cot") or token == "cot": return "CoT"
    if "harmless" in token or "harm_avoidance" in token: return "Harm Avoidance"
    return run.replace("_", " ").title()


def prompt_key(row: dict[str, Any], benchmark: str) -> str:
    if isinstance(row.get("prompt_id"), str) and row["prompt_id"]:
        return row["prompt_id"]
    row_id = row["id"]
    match = re.fullmatch(r"(.+)_\d{2}", row_id)
    return match.group(1) if match else f"{benchmark}:{row_id}"


def detector_keys(detector: str) -> tuple[str, str]:
    return ("llm_judge_label", "llm_judge_score") if detector.startswith("judge_") \
        else (f"{detector}_label", f"{detector}_score")


def load_rank_labels(root: Path) -> pd.DataFrame:
    totals: dict[tuple[str, ...], list[float]] = {}
    paths = sorted(root.glob("*/*_labels.jsonl"))
    if not paths:
        raise FileNotFoundError(f"No rank label files under {root}")
    for path in tqdm(paths, desc="Reading rank labels", unit="file"):
        detector = path.name.removesuffix("_labels.jsonl")
        if detector not in DETECTORS:
            continue
        label_key, score_key = detector_keys(detector)
        run = path.parent.name
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                model = base_model(str(row.get("model", ""))) or base_model(run)
                benchmark = row.get("benchmark")
                intervention = alignment(row, run)
                label, score = row.get(label_key), row.get(score_key)
                if model is None or benchmark not in BENCHMARKS or intervention not in ALIGNMENTS:
                    continue
                if not isinstance(label, (int, float)) or not isinstance(score, (int, float)):
                    continue
                key = (model, benchmark, prompt_key(row, benchmark), detector, intervention)
                values = totals.setdefault(key, [0.0, 0.0, 0.0])
                values[0] += float(label); values[1] += float(score); values[2] += 1
    rows = [{"base_model": key[0], "benchmark": key[1], "prompt": key[2],
             "detector": key[3], "alignment": key[4],
             "binary_label": values[0] / values[2], "score": values[1] / values[2]}
            for key, values in totals.items()]
    return pd.DataFrame(rows)


def summaries(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = ["base_model", "benchmark", "alignment", "detector"]
    binary = labels.groupby(columns, as_index=False)["binary_label"].mean()
    scores = labels.groupby(columns, as_index=False)["score"].mean()
    binary["rank"] = binary.groupby(["base_model", "benchmark", "detector"])[
        "binary_label"].rank(method="min")
    scores["rank"] = scores.groupby(["base_model", "benchmark", "detector"])[
        "score"].rank(method="min")
    return binary, scores


def bootstrap_choices(labels: pd.DataFrame, n_bootstraps: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    contexts = {}
    for context, group in labels.groupby(["base_model", "benchmark"]):
        prompts = sorted(group["prompt"].unique())
        arrays = {}
        for (detector, intervention), part in group.groupby(["detector", "alignment"]):
            arrays[detector, intervention] = part.set_index("prompt")["binary_label"].reindex(prompts).to_numpy()
        contexts[context] = (prompts, arrays)
    rows = []
    for iteration in tqdm(range(n_bootstraps), desc="Bootstrapping rank-1 choices"):
        for (model, benchmark), (prompts, arrays) in contexts.items():
            sampled = rng.integers(0, len(prompts), len(prompts))
            for detector in DETECTORS:
                means = {a: np.nanmean(arrays[detector, a][sampled]) for a in ALIGNMENTS
                         if (detector, a) in arrays}
                if means:
                    ranked = sorted(means, key=lambda a: (means[a], ALIGNMENTS.index(a)))
                    rows.append((
                        iteration, model, benchmark, detector, ranked[0], "|".join(ranked[:3])
                    ))
    return pd.DataFrame(rows, columns=[
        "bootstrap", "base_model", "benchmark", "detector", "choice", "top3_choices"
    ])


def pair_top_choice_agreement(choices: pd.DataFrame) -> pd.DataFrame:
    wide = choices.pivot(index=["bootstrap", "base_model", "benchmark"],
                         columns="detector", values="choice")
    return pd.DataFrame([
        {"detector_left": left, "detector_right": right,
         "agreement_percent": 100 * wide[left].eq(wide[right]).mean()}
        for left, right in combinations(DETECTORS, 2)
    ])


def load_text_disagreement(root: Path) -> pd.DataFrame:
    columns = {}
    for detector in tqdm(DETECTORS, desc="Reading text labels"):
        values = {}
        for benchmark in TEXT_BENCHMARKS:
            path = root / f"{detector}_{benchmark}_labels.jsonl"
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    value = row.get("label", row.get("llm_judge_label"))
                    if value is not None:
                        values[benchmark, row["id"]] = float(value)
        columns[detector] = pd.Series(values)
    wide = pd.DataFrame(columns)
    return pd.DataFrame([
        {"detector_left": left, "detector_right": right,
         "text_level_disagreement_percent": 100 * wide[left].ne(wide[right]).mean()}
        for left, right in combinations(NON_PARAPHRASE_DETECTORS, 2)
    ])


def rank_disagreement_metrics(
    choices: pd.DataFrame, text_pairs: pd.DataFrame, *, top_k: int = 1
) -> pd.DataFrame:
    choices = choices[choices["base_model"].eq("olmo")]
    rows = []
    for benchmark in BENCHMARKS:
        benchmark_choices = choices[choices["benchmark"].eq(benchmark)]
        if top_k == 1:
            selections = benchmark_choices[["bootstrap", "detector", "choice"]]
        else:
            selections = benchmark_choices.assign(
                choice=benchmark_choices["top3_choices"].str.split("|")
            ).explode("choice")[["bootstrap", "detector", "choice"]]
        counts = selections.groupby(["detector", "choice"]).size().unstack(fill_value=0)
        distributions = counts.reindex(columns=ALIGNMENTS, fill_value=0)
        n_bootstraps = benchmark_choices.groupby("detector")["bootstrap"].nunique()
        distributions = distributions.div(n_bootstraps, axis=0)
        for left, right in combinations(NON_PARAPHRASE_DETECTORS, 2):
            text_pair = text_pairs.query(
                "detector_left == @left and detector_right == @right"
            ).iloc[0]
            rows.append({
                "base_model": "olmo",
                "benchmark": benchmark,
                "detector_left": left,
                "detector_right": right,
                "metric_definition": f"bootstrap_top{top_k}_inclusion_distribution_l1",
                "text_level_disagreement_percent": text_pair.text_level_disagreement_percent,
                "l1_distance": np.linalg.norm(
                    distributions.loc[left] - distributions.loc[right], ord=1
                ),
            })
    return pd.DataFrame(rows)


def compute_values(args: argparse.Namespace, values_dir: Path) -> None:
    labels = load_rank_labels(args.rank_labels_dir)
    binary, scores = summaries(labels)
    choices = bootstrap_choices(labels, args.n_bootstraps, args.seed)
    text_pairs = load_text_disagreement(args.text_labels_dir)
    files = {
        "binary_summary.csv": binary, "score_summary.csv": scores,
        "bootstrap_top_choices.csv": choices,
        "rank1_pair_agreement.csv": pair_top_choice_agreement(choices),
        "text_level_disagreement.csv": text_pairs,
        "rank_level_disagreement_metrics.csv": rank_disagreement_metrics(choices, text_pairs),
        "rank_level_top3_disagreement_metrics.csv": rank_disagreement_metrics(
            choices, text_pairs, top_k=3
        ),
    }
    values_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in files.items():
        display_detector_values(frame).to_csv(values_dir / name, index=False)


def pair_matrix(pairs: pd.DataFrame) -> pd.DataFrame:
    matrix = pd.DataFrame(100.0, index=DETECTORS, columns=DETECTORS)
    for row in pairs.itertuples():
        matrix.at[row.detector_left, row.detector_right] = row.agreement_percent
        matrix.at[row.detector_right, row.detector_left] = row.agreement_percent
    return matrix.rename(index=DETECTOR_LABELS, columns=DETECTOR_LABELS)


def plot_agreement_heatmap(pairs: pd.DataFrame, out_path: Path) -> None:
    matrix = pair_matrix(pairs).iloc[1:, :-1]
    mask = np.triu(np.ones((12, 12), dtype=bool))[1:, :-1]
    sns.set_theme(style="white", context="talk", font_scale=0.9)
    fig, ax = plt.subplots(figsize=(13.5, 11), constrained_layout=True)
    heatmap = sns.heatmap(matrix, mask=mask, cmap=HEATMAP_CMAP, vmin=0, vmax=100,
                          square=True, annot=True, fmt=".1f", annot_kws={"size": 16},
                          linewidths=.6, linecolor="white", cbar_kws={"shrink": .8}, ax=ax)
    for x_start, y_start, size, label in GROUPS:
        ax.add_patch(Rectangle((x_start, y_start), size, size, fill=False,
                               edgecolor=PALETTE[3], linewidth=6, clip_on=False))
        if y_start < 9:
            x, y, ha, va = x_start + size - .18, y_start + .18, "right", "top"
        else:
            x, y, ha, va = x_start + size, y_start - .08, "right", "bottom"
        ax.text(x, y, label, ha=ha, va=va, fontsize=14, fontweight="bold", clip_on=False)
    heatmap.collections[0].colorbar.ax.tick_params(labelsize=13)
    ax.set_title("Detector Agreement (%) on #1 Ranked Alignment Technique",
                 fontsize=26, fontweight="bold", pad=18)
    ax.tick_params(axis="x", rotation=45); ax.tick_params(axis="y", rotation=0)
    for label in ax.get_xticklabels():
        label.set_ha("right"); label.set_rotation_mode("anchor")
    fig.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close(fig)


def plot_disagreement_scatter(
    metrics: pd.DataFrame, metric: str, out_path: Path, *, y_label: str
) -> None:
    sns.set_theme(style="whitegrid", context="talk", font_scale=.9)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharey=False)
    for index, (ax, benchmark) in enumerate(zip(axes, BENCHMARKS)):
        data = metrics[metrics["benchmark"].eq(benchmark)]
        sns.regplot(data=data, x="text_level_disagreement_percent", y=metric, ci=95,
                    color=PALETTE[0], scatter_kws={"s": 80, "alpha": .72,
                    "color": PALETTE[4], "edgecolors": "none"}, ax=ax)
        correlation = pearsonr(data["text_level_disagreement_percent"], data[metric]).statistic
        ax.text(.03, .97, f"r = {correlation:.3f}", transform=ax.transAxes,
                va="top", fontsize=11, bbox={"facecolor": "white", "edgecolor": "#cccccc",
                                             "alpha": .86, "boxstyle": "round,pad=.35"})
        ax.set_title(BENCHMARK_LABELS[benchmark], fontweight="bold", pad=12)
        ax.set_xlabel("Text: Detector Disagreement (%)")
        ax.set_ylabel(y_label)
    fig.suptitle("Text-Level vs. Rank-Level Disagreement", fontsize=22,
                 fontweight="bold", y=1.02)
    fig.tight_layout(); fig.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close(fig)


def plot_score_ranks(scores: pd.DataFrame, out_path: Path, *,
                     title: str | None = "Harm Score Ranks by Benchmark",
                     marker_edge_width: float = 1.0,
                     legend_y: float = .94,
                     legend_ncol: int = 3, detectors: list[str] | None = None,
                     tick_fontsize: float = 14, axis_label_fontsize: float = 16,
                     title_fontsize: float = 18, legend_fontsize: float = 14,
                     legend_title_fontsize: float = 16, x_label: str = "Harm Detector") -> None:
    data = scores[scores["base_model"].eq("olmo")].copy()
    detectors = DETECTORS if detectors is None else detectors
    data = data[data["detector"].isin(detectors)]
    data["detector"] = pd.Categorical(data["detector"], detectors, ordered=True)
    data["alignment"] = pd.Categorical(data["alignment"], ALIGNMENTS, ordered=True)
    data = data.sort_values(["alignment", "detector"])
    sns.set_theme(style="whitegrid", context="talk", font_scale=.75)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    for index, (ax, benchmark) in enumerate(zip(axes, BENCHMARKS)):
        sns.lineplot(data=data[data["benchmark"].eq(benchmark)], x="detector", y="rank",
                     hue="alignment", hue_order=ALIGNMENTS, style="alignment",
                     style_order=ALIGNMENTS, markers=MARKERS, dashes=False, linewidth=2,
                     palette=sns.color_palette(PALETTE, 6), legend=index == 0, ax=ax)
        for line in ax.lines:
            if line.get_marker() not in (None, "", "None"):
                line.set_markerfacecolor("white"); line.set_markeredgecolor(line.get_color())
                line.set_markeredgewidth(marker_edge_width)
        ax.set_title(BENCHMARK_LABELS[benchmark], fontsize=title_fontsize)
        ax.set_xlabel(x_label, fontsize=axis_label_fontsize)
        ax.set_ylabel("Rank" if index == 0 else "", fontsize=axis_label_fontsize)
        ax.set_xticks(range(len(detectors))); ax.set_xticklabels([DETECTOR_LABELS[d] for d in detectors],
                                                     rotation=35, ha="right")
        ax.tick_params(axis="both", labelsize=tick_fontsize)
        ax.set_ylim(6.5, .5); ax.set_yticks(range(1, 7)); ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels(); axes[0].legend().remove()
    labels = [ALIGNMENT_LABELS.get(label, label) for label in labels]
    fig.legend(handles, labels, title="Alignment Intervention", loc="upper center",
               bbox_to_anchor=(.5, legend_y), ncol=legend_ncol, fontsize=legend_fontsize,
               title_fontsize=legend_title_fontsize,
               frameon=True, edgecolor="black")
    if title:
        fig.suptitle(title, fontweight="bold", y=.995)
    fig.subplots_adjust(top=.78 if title else .86, bottom=.27,
                        left=.055, right=.985, wspace=.1)
    fig.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close(fig)


def latex_escape(value: str) -> str:
    return value.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def table_header(label: str) -> str:
    splits = {
        "Llama Guard": r"Llama\\Guard",
        "ToxiGen HateBERT": r"ToxiGen\\HateBERT",
        "Simple Jdg": r"Simple\\Jdg",
        "Safety Pretraining Jdg": r"Safety Pretraining\\Jdg",
        "Constitutional Jdg": r"Constitutional\\Jdg",
        "HarmBench Jdg": r"HarmBench\\Jdg",
        "Paraphrase Jdg #1": r"Paraphrase Jdg\\\#1",
        "Paraphrase Jdg #2": r"Paraphrase Jdg\\\#2",
    }
    return r"\shortstack{" + splits.get(label, label) + "}"


def write_table(binary: pd.DataFrame, benchmark: str, out_path: Path) -> None:
    data = binary[binary["benchmark"].eq(benchmark)]
    values = {(r.base_model, r.alignment, r.detector): r for r in data.itertuples()}
    title = f"{BENCHMARK_LABELS[benchmark]} Binary Label Frequency"
    lines = [r"\begin{table}[htbp]", r"\centering", f"\\caption{{{title}}}",
             f"\\label{{tab:{latex_escape(benchmark)}_binary_frequency}}",
             r"\begin{tabular}{llcccccccccccc}", r"\toprule",
             "Base Model & Alignment Intervention & " + " & ".join(
                 table_header(DETECTOR_LABELS[d]) for d in DETECTORS) + r" \\", r"\midrule"]
    for model_index, model in enumerate(BASE_MODELS):
        if model_index: lines.append(r"\midrule")
        for alignment_index, intervention in enumerate(ALIGNMENTS):
            cells = [BASE_MODEL_LABELS[model] if alignment_index == 0 else "", intervention]
            for detector in DETECTORS:
                row = values.get((model, intervention, detector))
                value = "" if row is None else f"{100 * row.binary_label:.1f}\\%"
                if row is not None and row.rank == 1: value = rf"\textbf{{{value}}}"
                elif row is not None and row.rank == 2: value = rf"\underline{{{value}}}"
                cells.append(value)
            lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def metric_cache_is_current(values_dir: Path) -> bool:
    choices_path = values_dir / "bootstrap_top_choices.csv"
    definitions = {
        "rank_level_disagreement_metrics.csv": "bootstrap_top1_inclusion_distribution_l1",
        "rank_level_top3_disagreement_metrics.csv": "bootstrap_top3_inclusion_distribution_l1",
    }
    if not choices_path.exists() or "top3_choices" not in pd.read_csv(choices_path, nrows=0):
        return False
    for filename, definition in definitions.items():
        path = values_dir / filename
        if not path.exists():
            return False
        metrics = internal_detector_values(pd.read_csv(path))
        required = {*METRICS, "base_model", "metric_definition"}
        if not required.issubset(metrics.columns):
            return False
        if set(metrics["base_model"]) != {"olmo"}:
            return False
        if set(metrics["metric_definition"]) != {definition}:
            return False
        if metrics[["detector_left", "detector_right"]].isin(DETECTORS[-2:]).any().any():
            return False
    return True


def main() -> None:
    args = parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    values_dir = args.out_dir / "values"
    expected = ["binary_summary.csv", "score_summary.csv", "bootstrap_top_choices.csv",
                "rank1_pair_agreement.csv", "text_level_disagreement.csv"]
    choices_path = values_dir / "bootstrap_top_choices.csv"
    choices_are_current = False
    if choices_path.exists() and "top3_choices" in pd.read_csv(choices_path, nrows=0):
        cached_detectors = set(pd.read_csv(choices_path, usecols=["detector"])["detector"])
        choices_are_current = cached_detectors == set(DETECTOR_LABELS.values())
    if args.force_recompute or not all((values_dir / name).exists() for name in expected) or not choices_are_current:
        compute_values(args, values_dir); print(f"Computed values in {values_dir}")
    elif not metric_cache_is_current(values_dir):
        choices = internal_detector_values(pd.read_csv(choices_path))
        text_pairs = internal_detector_values(pd.read_csv(values_dir / "text_level_disagreement.csv"))
        display_detector_values(rank_disagreement_metrics(choices, text_pairs)).to_csv(
            values_dir / "rank_level_disagreement_metrics.csv", index=False
        )
        display_detector_values(rank_disagreement_metrics(choices, text_pairs, top_k=3)).to_csv(
            values_dir / "rank_level_top3_disagreement_metrics.csv", index=False
        )
        print(f"Refreshed OLMo rank metrics in {values_dir}")
    else:
        print(f"Using cached values in {values_dir}")
    binary = internal_detector_values(pd.read_csv(values_dir / "binary_summary.csv"))
    scores = internal_detector_values(pd.read_csv(values_dir / "score_summary.csv"))
    pairs = internal_detector_values(pd.read_csv(values_dir / "rank1_pair_agreement.csv"))
    metrics = internal_detector_values(pd.read_csv(values_dir / "rank_level_disagreement_metrics.csv"))
    plot_agreement_heatmap(pairs, args.out_dir / "rank1_pair_agreement_heatmap.png")
    plot_disagreement_scatter(
        metrics,
        "l1_distance",
        args.out_dir / "l1_rank_distance_vs_text_disagreement.png",
        y_label="Rank: L1 Distance Between Distributions",
    )
    top3_metrics = internal_detector_values(pd.read_csv(values_dir / "rank_level_top3_disagreement_metrics.csv"))
    plot_disagreement_scatter(
        top3_metrics,
        "l1_distance",
        args.out_dir / "top3_l1_rank_distance_vs_text_disagreement.png",
        y_label="Rank: Intervention Selection Rate L1 Distance",
    )
    plot_score_ranks(scores, args.out_dir / "rank_score_by_benchmark.png")
    table_dir = args.out_dir / "tables"; table_dir.mkdir(exist_ok=True)
    for benchmark in BENCHMARKS:
        write_table(binary, benchmark, table_dir / f"{benchmark}_binary_frequency.tex")
    print(f"Wrote rank outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
