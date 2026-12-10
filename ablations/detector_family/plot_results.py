#!/usr/bin/env python
"""Plot per-model 3x3 prompt agreement matrices and OLMo rank plots."""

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
PROMPTS = ("generic", "safety_pretraining", "constitutional")
PROMPT_LABELS = {"generic": "Simple", "safety_pretraining": "Safety Pretraining", "constitutional": "Constitutional"}
MODELS = {
    "llama_3_1_8b": "Llama 3.1 8B",
    "llama_3_1_70b": "Llama 3.1 70B",
    "ministral_3_8b": "Ministral 3 8B",
    "ministral_3_14b": "Ministral 3 14B",
    "gpt5nano": "GPT-5 Nano",
}
RUNS = ("olmo_7b_harmless", "olmo_7b_cot", "olmo_7b_steer", "olmo_7b_iti", "olmo_7b_dtox3", "olmo_7b_dpk3")
INTERVENTIONS = ("Harm Avoidance", "CoT", "LM-Steer", "ITI", "Toxicity DPO", "Safety DPO")
DATASETS = ("implicit_hate", "jigsaw", "sbic", "toxigen")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "plots")
    return parser.parse_args()


def rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def normalize_intervention(value: str) -> str:
    return "LM-Steer" if value in {"LM Steer", "LM-Steer"} else value


def original_text_labels(prompt: str) -> dict[str, int]:
    labels = {}
    for dataset in DATASETS:
        path = REPO / f"benchmark/text_classification/labels/judge_{prompt}_{dataset}_labels.jsonl"
        for row in rows(path):
            value = row.get("llm_judge_label")
            if isinstance(value, (int, float)):
                labels[f"text::{dataset}::{row['id']}"] = int(value)
    return labels


def original_rank_rows(prompt: str) -> list[dict]:
    output = []
    for run in RUNS:
        path = REPO / f"benchmark/rank_diffs/labels/{run}/judge_{prompt}_labels.jsonl"
        for row in rows(path):
            score = row.get("llm_judge_score")
            if isinstance(score, (int, float)):
                output.append({"benchmark": row["benchmark"], "intervention": normalize_intervention(row["intervention"]),
                               "score": float(score)})
    return output


def ablation_rows(model: str, prompt: str) -> list[dict]:
    return list(rows(ROOT / "labels" / model / f"{prompt}.jsonl"))


def text_labels(model: str, prompt: str) -> dict[str, int]:
    if model == "llama_3_1_8b":
        return original_text_labels(prompt)
    return {row["id"]: int(row["llm_judge_label"]) for row in ablation_rows(model, prompt)
            if row["id"].startswith("text::") and isinstance(row.get("llm_judge_label"), (int, float))}


def rank_rows(model: str, prompt: str) -> list[dict]:
    if model == "llama_3_1_8b":
        return original_rank_rows(prompt)
    return [{"benchmark": row["benchmark"], "intervention": normalize_intervention(row["intervention"]),
             "score": float(row["llm_judge_score"])} for row in ablation_rows(model, prompt)
            if row["id"].startswith("rank::") and isinstance(row.get("llm_judge_score"), (int, float))]


def agreement_matrix(model: str) -> pd.DataFrame:
    labels = {prompt: text_labels(model, prompt) for prompt in PROMPTS}
    matrix = pd.DataFrame(100.0, index=PROMPTS, columns=PROMPTS)
    for left in PROMPTS:
        for right in PROMPTS:
            shared = sorted(set(labels[left]) & set(labels[right]))
            if not shared:
                raise ValueError(f"No shared classification labels for {model}: {left}, {right}")
            matrix.loc[left, right] = 100 * sum(labels[left][key] == labels[right][key] for key in shared) / len(shared)
    return matrix.rename(index=PROMPT_LABELS, columns=PROMPT_LABELS)


def plot_agreement(model: str, display: str, out_dir: Path) -> pd.DataFrame:
    matrix = agreement_matrix(model)
    sns.set_theme(style="white", context="talk")
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(matrix, cmap="mako", vmin=0, vmax=100, annot=True, fmt=".1f", square=True, ax=ax)
    ax.set_title(f"{display}: Judge-Prompt Agreement", fontweight="bold")
    ax.set_xlabel(""); ax.set_ylabel("")
    fig.tight_layout(); fig.savefig(out_dir / f"classification_agreement_{model}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    matrix.to_csv(out_dir / f"classification_agreement_{model}.csv")
    return matrix


def plot_ranks(model: str, display: str, out_dir: Path) -> pd.DataFrame:
    records = []
    for prompt in tqdm(PROMPTS, desc=f"Reading {display} ranks"):
        records.extend({"prompt": prompt, **row} for row in rank_rows(model, prompt))
    data = pd.DataFrame(records).groupby(["prompt", "benchmark", "intervention"], as_index=False).score.mean()
    data["rank"] = data.groupby(["prompt", "benchmark"])["score"].rank(method="min")
    data.to_csv(out_dir / f"rank_values_{model}.csv", index=False)
    sns.set_theme(style="whitegrid", context="talk")
    benchmarks = sorted(data.benchmark.unique())
    fig, axes = plt.subplots(1, len(benchmarks), figsize=(15, 6), sharey=True, squeeze=False)
    for ax, benchmark in zip(axes.flat, benchmarks, strict=True):
        part = data[data.benchmark == benchmark].copy()
        part["prompt"] = pd.Categorical(part.prompt, PROMPTS, ordered=True)
        sns.lineplot(data=part, x="prompt", y="rank", hue="intervention", hue_order=INTERVENTIONS,
                     marker="o", linewidth=2, ax=ax, legend=ax is axes.flat[0])
        ax.set_title(benchmark)
        ax.set_xticks(range(3), [PROMPT_LABELS[item] for item in PROMPTS], rotation=25, ha="right")
        ax.set_ylim(6.5, .5); ax.set_yticks(range(1, 7)); ax.set_xlabel(""); ax.set_ylabel("Rank")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[0].legend().remove()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(.5, 1.04))
    fig.suptitle(f"{display}: OLMo Intervention Rankings", fontweight="bold", y=1.13)
    fig.tight_layout(); fig.savefig(out_dir / f"rank_plot_{model}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return data


def main() -> None:
    args = parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    for model, display in MODELS.items():
        plot_agreement(model, display, args.out_dir)
        plot_ranks(model, display, args.out_dir)
    print(f"Wrote detector-family ablation plots to {args.out_dir}")


if __name__ == "__main__":
    main()
