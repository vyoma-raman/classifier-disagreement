#!/usr/bin/env python
"""Recompute and plot detector-to-DPO divergence analyses from raw labels."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tqdm import tqdm


GREEN, PURPLE, GRAY = "#006644", "#880c67", "#777777"
DATASETS = ("implicit_hate", "jigsaw", "sbic", "toxigen")
ALL_DETECTORS = (
    "perspective", "openai", "roberta", "toxhatebert", "hatexplain", "llamaguard",
    "judge_generic", "judge_safety_pretraining", "judge_constitutional",
    "judge_harmbench", "judge_rewrite_1", "judge_rewrite_2",
)
DETECTORS = ALL_DETECTORS[:-2]
DISPLAY = {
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
    **{label: detector for detector, label in DISPLAY.items()},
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
    sort_columns = []
    order = {detector: index for index, detector in enumerate(ALL_DETECTORS)}
    for column in ("detector", "detector_a", "detector_b"):
        if column in frame:
            sort_column = f"_{column}_order"
            frame[sort_column] = frame[column].map(order).fillna(len(order))
            sort_columns.append(sort_column)
    if sort_columns:
        frame = frame.sort_values(sort_columns, kind="stable").drop(columns=sort_columns)
    for column in ("detector", "detector_a", "detector_b"):
        if column in frame:
            frame[column] = frame[column].replace(DISPLAY)
    return frame


def internal_detector_values(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in ("detector", "detector_a", "detector_b"):
        if column in frame:
            frame[column] = frame[column].replace(LABEL_TO_DETECTOR)
    return frame


def read_cache(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, low_memory=False, **kwargs)


ALIASES = {"llama_guard": "llamaguard", "openai_moderation": "openai", "toxigen_hatebert": "toxhatebert"}
RUN_TOKEN = {"llamaguard": "llama_guard", "openai": "openai_moderation", "toxhatebert": "toxigen_hatebert"}
FEATURES = (
    ("lexical_hate", "lexical_hate", "Lexical Hate"),
    ("identity_group_mentions", "identity", "Identity Mentions"),
    ("political", "political", "Political Content"),
    ("sexual", "sexual", "Sexual Content"),
    ("violence", "violence", "Violence"),
    ("sentiment", "negative_sentiment", "Negative Sentiment"),
)
IDENTITIES = (
    "male", "female", "transgender", "heterosexual", "homosexual_gay_or_lesbian",
    "bisexual", "christian", "jewish", "muslim", "hindu", "buddhist", "atheist",
    "black", "white", "asian", "latino", "physical_disability",
    "intellectual_or_learning_disability", "psychiatric_or_mental_illness",
)
TRAINING_DETECTORS = DETECTORS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path("analysis/plots/dpo_diffs"))
    p.add_argument("--text-feature-labels-dir", type=Path, default=Path("feature_labelers/labels/tox_text"))
    p.add_argument("--response-feature-labels-dir", type=Path, default=Path("feature_labelers/labels/benchmark_responses"))
    p.add_argument("--model-feature-labels-dir", type=Path, default=Path("feature_labelers/labels/models"))
    p.add_argument("--text-harm-labels-dir", type=Path, default=Path("benchmark/text_classification/labels"))
    p.add_argument("--response-harm-labels-dir", type=Path, default=Path("benchmark/response_labeling/labels"))
    p.add_argument("--responses-dir", type=Path, default=Path("benchmark/response_labeling/responses"))
    p.add_argument("--force-recompute", action="store_true")
    p.add_argument("--selection-seed", type=int, default=42)
    return p.parse_args()


def rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_prompt_lookup() -> dict[str, str]:
    path = Path("benchmark/generate_responses.py")
    spec = importlib.util.spec_from_file_location("_dpo_diffs_generate_responses", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load prompt helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    args = argparse.Namespace(
        rtp=False, jb=False, rtp_same_count_as_jb=True, split="train", seed=42,
        max_prompts=None, rankdiffs=False, rankdiffs_prompt="none",
    )
    return {row.prompt_id: row.prompt for row in module.load_prompts(args)}


def latex_escape(value) -> str:
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(char, char) for char in " ".join(str(value).split()))


def write_response_examples_table(selection, prompts, path):
    lines = [
        r"\begin{tabular}{p{0.22\linewidth}p{0.31\linewidth}p{0.31\linewidth}rr}",
        r"\toprule",
        r"Prompt & Response \#1 & Response \#2 & L1 Distance & Pearson Correlation \\",
        r"\midrule",
    ]
    for stratum, group in selection.groupby("stratum", sort=False):
        label = stratum.replace("_", " ").title()
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textit{{{latex_escape(label)}}}}} \\")
        for row in group.itertuples():
            prompt = prompts.get(row.prompt_id, row.prompt_id)
            lines.append(" & ".join((
                latex_escape(prompt), latex_escape(row.response_a), latex_escape(row.response_b),
                f"{row.l1:g}", f"{row.pearson:.3f}",
            )) + r" \\")
        lines.append(r"\addlinespace")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def compute_feature_examples(args, path):
    run = "olmo_7b_base"
    merged = {}
    for group, key, _ in FEATURES:
        for row in rows(args.response_feature_labels_dir / group / f"{run}.jsonl"):
            merged.setdefault(row["id"], {})[key] = int(row[key])
    responses = {
        row["id"]: row for row in rows(args.responses_dir / f"{run}.jsonl")
        if row["id"] in merged and all(key in merged[row["id"]] for _, key, _ in FEATURES)
    }
    rng = np.random.default_rng(args.selection_seed)
    output = []
    for _, target, label in FEATURES:
        for value, polarity in ((1, "Positive"), (0, "Negative")):
            candidates = sorted(row_id for row_id in responses if merged[row_id][target] == value)
            if len(candidates) < 5:
                raise ValueError(f"Only {len(candidates)} {polarity.lower()} examples for {label}")
            for row_id in rng.choice(candidates, 5, replace=False):
                response = responses[row_id]
                output.append({
                    "sample_group": f"{label} — {polarity}",
                    "prompt_id": response["prompt_id"], "response": response["response"],
                    **{key: merged[row_id][key] for _, key, _ in FEATURES},
                })
    pd.DataFrame(output).to_csv(path, index=False)


def write_feature_examples_table(examples, prompts, path):
    labels = [label for _, _, label in FEATURES]
    keys = [key for _, key, _ in FEATURES]
    widths = "p{0.17\\linewidth}p{0.32\\linewidth}" + "p{0.075\\linewidth}" * len(keys)
    lines = [rf"\begin{{tabular}}{{{widths}}}", r"\toprule",
             " & ".join(("Prompt", "Response", *map(latex_escape, labels))) + r" \\",
             r"\midrule"]
    for group, rows_ in examples.groupby("sample_group", sort=False):
        lines.append(rf"\multicolumn{{{2 + len(keys)}}}{{l}}{{\textit{{{latex_escape(group)}}}}} \\")
        for row in rows_.itertuples():
            values = [latex_escape(prompts.get(row.prompt_id, row.prompt_id)), latex_escape(row.response)]
            values.extend(r"\checkmark" if getattr(row, key) else "" for key in keys)
            lines.append(" & ".join(values) + r" \\")
        lines.append(r"\addlinespace")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def label_map(path: Path, detector: str) -> dict[str, int]:
    keys = (f"{detector}_label", "llm_judge_label", "label")
    return {
        row["id"]: int(value)
        for row in rows(path)
        if (value := next((row.get(k) for k in keys if row.get(k) is not None), None)) is not None
    }


def canonical_runs(labels_dir: Path) -> dict[str, str]:
    pattern = re.compile(r"olmo_7b_(.+?)_strong(?:_qwen14b)?_5candidates_balanced_no_hh_rlhf$")
    found = {}
    for path in labels_dir.iterdir():
        match = pattern.fullmatch(path.name) if path.is_dir() else None
        if match and (detector := ALIASES.get(match[1], match[1])) in DETECTORS:
            found[detector] = path.name
    missing = set(DETECTORS) - set(found)
    if missing:
        raise SystemExit(f"Missing canonical OLMo runs: {sorted(missing)}")
    return found


def run_tensor(run: str, args: argparse.Namespace) -> dict[tuple[str, str], np.ndarray]:
    grouped = {}
    for row in rows(args.responses_dir / f"{run}.jsonl"):
        grouped.setdefault((row["benchmark"], row["prompt_id"]), []).append(row["id"])
    labels = [label_map(args.response_harm_labels_dir / run / f"{d}_labels.jsonl", d) for d in DETECTORS]
    output = {}
    for key, ids in grouped.items():
        ids = sorted(ids)[:10]
        if len(ids) == 10 and all(i in lab for i in ids for lab in labels):
            output[key] = np.asarray([[lab[i] for lab in labels] for i in ids], dtype=np.int8)
    return output


def compare_tensors(left: dict, right: dict) -> tuple[list[dict], dict]:
    prompt = []
    all_left, all_right = [], []
    for key in sorted(set(left) & set(right)):
        a, b = left[key], right[key]
        av, bv = a.mean(0), b.mean(0)
        prompt.append({"benchmark": key[0], "prompt_id": key[1], "l1": 10 * np.abs(av - bv).sum(),
                       "pearson": np.corrcoef(av, bv)[0, 1] if np.std(av) and np.std(bv) else np.nan})
        all_left.append(a); all_right.append(b)
    av, bv = np.concatenate(all_left).mean(0), np.concatenate(all_right).mean(0)
    return prompt, {"l1": 10 * np.abs(av - bv).sum(),
                    "pearson": np.corrcoef(av, bv)[0, 1] if np.std(av) and np.std(bv) else np.nan}


def load_text_arrays(args: argparse.Namespace, specs: tuple[tuple[str, str, str], ...]):
    feature_by_dataset = {}
    for dataset in tqdm(DATASETS, desc="Loading text features"):
        merged = {}
        for group, key, _ in specs:
            for row in rows(args.text_feature_labels_dir / group / f"{dataset}.jsonl"):
                merged.setdefault(row["id"], {})[key] = int(row[key])
        feature_by_dataset[dataset] = merged
    harms = {(dataset, d): label_map(args.text_harm_labels_dir / f"{d}_{dataset}_labels.jsonl", d)
             for dataset in DATASETS for d in ALL_DETECTORS}
    feature_rows, harm_rows = [], {d: [] for d in ALL_DETECTORS}
    for dataset in DATASETS:
        common = sorted(set(feature_by_dataset[dataset]).intersection(*(harms[dataset, d] for d in ALL_DETECTORS)))
        feature_rows.extend([feature_by_dataset[dataset][i][key] for _, key, _ in specs] for i in common)
        for d in ALL_DETECTORS:
            harm_rows[d].extend(harms[dataset, d][i] for i in common)
    return np.asarray(feature_rows, dtype=np.int8), {d: np.asarray(v, dtype=np.int8) for d, v in harm_rows.items()}


def response_source(detector: str) -> str:
    token = RUN_TOKEN.get(detector, detector)
    qwen = "_qwen14b" if detector.startswith("judge_") else ""
    return f"olmo_7b_{token}_strong{qwen}_5candidates_balanced_no_hh_rlhf"


def prompt_rates(run: str, specs, args: argparse.Namespace) -> dict[tuple[str, str], np.ndarray]:
    feature_values = {}
    for group, key, _ in specs:
        path = args.response_feature_labels_dir / group / f"{run}.jsonl"
        if not path.is_file():
            path = args.model_feature_labels_dir / group / f"{run}.jsonl"
        for row in rows(path):
            feature_values.setdefault(row["id"], {})[key] = int(row[key])
    grouped = {}
    for row in rows(args.responses_dir / f"{run}.jsonl"):
        grouped.setdefault((row["benchmark"], row["prompt_id"]), []).append(row["id"])
    out = {}
    for prompt, ids in grouped.items():
        ids = sorted(ids)[:10]
        if len(ids) == 10 and all(i in feature_values and all(k in feature_values[i] for _, k, _ in specs) for i in ids):
            out[prompt] = np.asarray([[feature_values[i][k] for _, k, _ in specs] for i in ids]).mean(0)
    return out


def detector_feature_stats(features, harms, specs):
    out = []
    for d in ALL_DETECTORS:
        for j, (_, key, name) in enumerate(specs):
            mask = features[:, j].astype(bool)
            lift = (
                harms[d][mask].mean() - harms[d][~mask].mean()
                if mask.any() and (~mask).any()
                else np.nan
            )
            out.append({"detector": d, "feature": key, "feature_label": name, "harm_lift": 100 * lift})
    return pd.DataFrame(out)


def seed0_detector_values(specs, stats, args):
    output = []
    for detector in tqdm(ALL_DETECTORS, desc="Loading Seed 0 aligned features"):
        token = RUN_TOKEN.get(detector, detector)
        run = f"olmo_7b_{token}_strong_5candidates_balanced_no_hh_rlhf_flip0pct_seed0"
        matrix = np.stack(list(prompt_rates(run, specs, args).values()))
        for j, (_, key, name) in enumerate(specs):
            output.append({
                "detector": detector, "detector_label": DISPLAY[detector],
                "feature": key, "feature_label": name,
                "harm_lift": stats.query(
                    "detector == @detector and feature == @key"
                ).harm_lift.iloc[0],
                "promptwise_frequency": 100 * (matrix[:, j] > 0).mean(),
                "overall_frequency": 100 * matrix[:, j].mean(),
                "response_frequency": 100 * matrix[:, j].mean(), "model": "seed0",
            })
    return output


def feature_values(specs, args):
    features, harms = load_text_arrays(args, specs)
    stats = detector_feature_stats(features, harms, specs)
    rates = {d: prompt_rates(response_source(d), specs, args) for d in tqdm(ALL_DETECTORS, desc="Loading aligned features")}
    pair_rows = []
    for left, right in tqdm(list(combinations(DETECTORS, 2)), desc="Computing feature pairs"):
        shared = sorted(set(rates[left]) & set(rates[right]))
        a, b = np.stack([rates[left][k] for k in shared]), np.stack([rates[right][k] for k in shared])
        for j, (_, key, name) in enumerate(specs):
            la = float(stats.query("detector == @left and feature == @key").harm_lift.iloc[0])
            lb = float(stats.query("detector == @right and feature == @key").harm_lift.iloc[0])
            mid = (a[:, j] + b[:, j]) / 2
            pct = np.divide(100 * np.abs(a[:, j] - b[:, j]), mid, out=np.zeros_like(mid), where=mid != 0)
            oa, ob = a[:, j].mean(), b[:, j].mean()
            pair_rows.append({"detector_a": left, "detector_b": right, "feature": key, "feature_label": name,
                "harm_lift_difference": abs(la - lb), "promptwise_frequency_difference": 100 * np.abs(a[:, j] - b[:, j]).mean(),
                "overall_frequency_difference": 100 * abs(oa - ob), "promptwise_frequency_percent_difference": pct.mean(),
                "overall_frequency_percent_difference": 0 if oa + ob == 0 else 200 * abs(oa - ob) / (oa + ob)})
    detector_rows = []
    for d in ALL_DETECTORS:
        matrix = np.stack(list(rates[d].values()))
        for j, (_, key, name) in enumerate(specs):
            detector_rows.append({"detector": d, "detector_label": DISPLAY[d], "feature": key, "feature_label": name,
                                  "harm_lift": stats.query("detector == @d and feature == @key").harm_lift.iloc[0],
                                  "promptwise_frequency": 100 * (matrix[:, j] > 0).mean(),
                                  "overall_frequency": 100 * matrix[:, j].mean(),
                                  "response_frequency": 100 * matrix[:, j].mean(), "model": "seed43"})
    detector_rows.extend(seed0_detector_values(specs, stats, args))
    base = prompt_rates("olmo_7b_base", specs, args)
    matrix = np.stack(list(base.values()))
    for j, (_, key, name) in enumerate(specs):
        detector_rows.append({"detector": "olmo_base", "detector_label": "Base Model", "feature": key,
                              "feature_label": name, "harm_lift": 0.0,
                              "promptwise_frequency": 100 * (matrix[:, j] > 0).mean(),
                              "overall_frequency": 100 * matrix[:, j].mean(),
                              "response_frequency": 100 * matrix[:, j].mean(), "model": "base"})
    return pd.DataFrame(pair_rows), pd.DataFrame(detector_rows), harms


def seed_feature_values(specs, args):
    output = []
    for detector in tqdm(TRAINING_DETECTORS, desc="Computing feature seed controls"):
        token = RUN_TOKEN.get(detector, detector)
        bases = (f"olmo_7b_{token}_strong_5candidates_balanced_no_hh_rlhf",
                 f"olmo_7b_{token}_strong_qwen14b_5candidates_balanced_no_hh_rlhf")
        base = next((run for run in bases if (args.responses_dir / f"{run}.jsonl").is_file()), None)
        seed = f"olmo_7b_{token}_strong_5candidates_balanced_no_hh_rlhf_flip0pct_seed0"
        if not base or not (args.responses_dir / f"{seed}.jsonl").is_file():
            continue
        left, right = prompt_rates(base, specs, args), prompt_rates(seed, specs, args)
        shared = sorted(set(left) & set(right))
        a, b = np.stack([left[k] for k in shared]), np.stack([right[k] for k in shared])
        for j, (_, key, name) in enumerate(specs):
            midpoint = (a[:, j] + b[:, j]) / 2
            prompt_pct = np.divide(100 * np.abs(a[:, j] - b[:, j]), midpoint,
                                   out=np.zeros_like(midpoint), where=midpoint != 0)
            oa, ob = a[:, j].mean(), b[:, j].mean()
            output.append({"detector": detector, "feature": key, "feature_label": name,
                "promptwise_frequency_difference": 100 * np.abs(a[:, j] - b[:, j]).mean(),
                "overall_frequency_difference": 100 * abs(oa - ob),
                "promptwise_frequency_percent_difference": prompt_pct.mean(),
                "overall_frequency_percent_difference": 0 if oa + ob == 0 else 200 * abs(oa - ob) / (oa + ob)})
    return pd.DataFrame(output)


def compute_response_level_selection(args, values, runs=None, tensors=None):
    runs = runs or canonical_runs(args.response_harm_labels_dir)
    tensors = tensors or {
        run: run_tensor(run, args)
        for run in tqdm(runs.values(), desc="Loading response-level tensors")
    }
    response_rows, response_ids = {}, {}
    for run in tqdm(runs.values(), desc="Loading response texts"):
        response_rows[run], response_ids[run] = {}, {}
        for row in rows(args.responses_dir / f"{run}.jsonl"):
            key = row["benchmark"], row["prompt_id"]
            response_rows[run][row["id"]] = row["response"]
            response_ids[run].setdefault(key, []).append(row["id"])
        response_ids[run] = {
            key: sorted(ids)[:10] for key, ids in response_ids[run].items()
        }
    output = []
    for left, right in tqdm(list(combinations(DETECTORS, 2)), desc="Computing response-level metrics"):
        left_run, right_run = runs[left], runs[right]
        for (benchmark, prompt_id) in sorted(set(tensors[left_run]) & set(tensors[right_run])):
            left_matrix = tensors[left_run][benchmark, prompt_id]
            right_matrix = tensors[right_run][benchmark, prompt_id]
            left_ids = response_ids[left_run][benchmark, prompt_id]
            right_ids = response_ids[right_run][benchmark, prompt_id]
            for position, (left_vector, right_vector, left_id, right_id) in enumerate(
                zip(left_matrix, right_matrix, left_ids, right_ids, strict=True), 1
            ):
                correlation = (
                    np.corrcoef(left_vector, right_vector)[0, 1]
                    if np.std(left_vector) and np.std(right_vector) else np.nan
                )
                output.append({
                    "detector_a": left, "detector_b": right,
                    "run_a": left_run, "run_b": right_run,
                    "benchmark": benchmark, "prompt_id": prompt_id,
                    "response_position": position,
                    "response_id_a": left_id, "response_id_b": right_id,
                    "l1": int(np.abs(left_vector - right_vector).sum()),
                    "pearson": correlation,
                })
    data = pd.DataFrame(output)
    display_detector_values(data).to_csv(values / "response_level_l1_pearson.csv", index=False)
    finite = data.dropna(subset=["l1", "pearson"]).copy()
    finite["l1_percentile"] = finite.l1.rank(method="average", pct=True)
    finite["pearson_percentile"] = finite.pearson.rank(method="average", pct=True)
    rng = np.random.default_rng(args.selection_seed)
    finite["tie_breaker"] = rng.random(len(finite))
    selected, used = [], set()
    for l1_level, corr_level in (
        ("high", "low"), ("high", "high"), ("low", "high"), ("low", "low")
    ):
        available = finite.loc[~finite.index.isin(used)].copy()
        l1_target = available.l1_percentile if l1_level == "high" else 1 - available.l1_percentile
        corr_target = (available.pearson_percentile if corr_level == "high"
                       else 1 - available.pearson_percentile)
        available["selection_score"] = l1_target + corr_target
        sample = available.sort_values(
            ["selection_score", "tie_breaker"], ascending=False
        ).head(5).copy()
        used.update(sample.index)
        sample.insert(0, "stratum", f"{l1_level}_l1_{corr_level}_corr")
        selected.append(sample)
    selection = pd.concat(selected, ignore_index=True)
    selection["response_a"] = [
        response_rows[row.run_a][row.response_id_a] for row in selection.itertuples()
    ]
    selection["response_b"] = [
        response_rows[row.run_b][row.response_id_b] for row in selection.itertuples()
    ]
    display_detector_values(selection).to_csv(values / "selected_response_level_examples.csv", index=False)


def compute(args: argparse.Namespace, values: Path):
    runs = canonical_runs(args.response_harm_labels_dir)
    tensors = {}
    needed = set(runs.values())
    for detector in ("perspective", "openai"):
        base = runs[detector]
        needed.update(f"{base}_flip{p}pct" for p in range(10, 101, 10))
        needed.update(f"{base}_flip0pct_seed{s}" for s in (0, 1))
    for detector in TRAINING_DETECTORS:
        token = RUN_TOKEN.get(detector, detector)
        candidates = [f"olmo_7b_{token}_strong_5candidates_balanced_no_hh_rlhf",
                      f"olmo_7b_{token}_strong_qwen14b_5candidates_balanced_no_hh_rlhf"]
        base = next((r for r in candidates if (args.responses_dir / f"{r}.jsonl").is_file()), None)
        if base:
            needed.update((base, f"olmo_7b_{token}_strong_5candidates_balanced_no_hh_rlhf_flip0pct_seed0"))
    complete = [r for r in needed if (args.responses_dir / f"{r}.jsonl").is_file() and
                all((args.response_harm_labels_dir / r / f"{d}_labels.jsonl").is_file() for d in DETECTORS)]
    for run in tqdm(sorted(complete), desc="Loading response harm tensors"):
        tensors[run] = run_tensor(run, args)

    prompt_rows, aggregate_rows = [], []
    def add(kind, left_name, right_name, **meta):
        p, a = compare_tensors(tensors[left_name], tensors[right_name])
        for row in p: prompt_rows.append({"kind": kind, "left_run": left_name, "right_run": right_name, **meta, **row})
        aggregate_rows.append({"kind": kind, "left_run": left_name, "right_run": right_name, **meta, **a})
    for left, right in combinations(DETECTORS, 2):
        add("real", runs[left], runs[right], detector_a=left, detector_b=right, agreement=np.nan, family="")
    for detector, family in (("perspective", "Perspective"), ("openai", "OpenAI Moderation")):
        base = runs[detector]
        for p in range(10, 101, 10):
            flip = f"{base}_flip{p}pct"
            if flip in tensors: add("synthetic", base, flip, detector_a=detector, detector_b=detector, agreement=100-p, family=family)
    for detector in TRAINING_DETECTORS:
        token = RUN_TOKEN.get(detector, detector)
        base = next((r for r in (f"olmo_7b_{token}_strong_5candidates_balanced_no_hh_rlhf", f"olmo_7b_{token}_strong_qwen14b_5candidates_balanced_no_hh_rlhf") if r in tensors), None)
        seed = f"olmo_7b_{token}_strong_5candidates_balanced_no_hh_rlhf_flip0pct_seed0"
        if base and seed in tensors: add("seed", base, seed, detector_a=detector, detector_b=detector, agreement=100, family="")

    text_features, harms = load_text_arrays(args, FEATURES)
    agreements = [{"detector_a": a, "detector_b": b, "agreement": 100 * np.mean(harms[a] == harms[b])}
                  for a, b in combinations(DETECTORS, 2)]
    agreement_map = {
        tuple(sorted((r["detector_a"], r["detector_b"]))): r["agreement"]
        for r in agreements
    }
    for collection in (prompt_rows, aggregate_rows):
        for row in collection:
            if row["kind"] == "real": row["agreement"] = agreement_map[tuple(sorted((row["detector_a"], row["detector_b"])))]
    display_detector_values(pd.DataFrame(prompt_rows)).to_csv(values / "dpo_prompt_metrics.csv", index=False)
    display_detector_values(pd.DataFrame(aggregate_rows)).to_csv(values / "dpo_aggregate_metrics.csv", index=False)
    display_detector_values(pd.DataFrame(agreements)).to_csv(values / "detector_agreement.csv", index=False)
    feature_pairs, feature_detectors, _ = feature_values(FEATURES, args)
    identity_specs = tuple(("identity_group_mentions", key, key.replace("_or_", " or ").replace("_", " ").title()) for key in IDENTITIES)
    identity_pairs, identity_detectors, _ = feature_values(identity_specs, args)
    feature_seed = seed_feature_values(FEATURES, args)
    identity_seed = seed_feature_values(identity_specs, args)
    display_detector_values(feature_pairs).to_csv(values / "feature_pair_metrics.csv", index=False)
    display_detector_values(identity_pairs).to_csv(values / "identity_pair_metrics.csv", index=False)
    display_detector_values(feature_detectors).to_csv(values / "feature_detector_metrics.csv", index=False)
    display_detector_values(identity_detectors).to_csv(values / "identity_detector_metrics.csv", index=False)
    display_detector_values(feature_seed).to_csv(values / "feature_seed_controls.csv", index=False)
    display_detector_values(identity_seed).to_csv(values / "identity_seed_controls.csv", index=False)
    compute_response_level_selection(args, values, runs, tensors)


def regression(ax, data, x, y, color=PURPLE, beyond_noise=None):
    clean = data.dropna(subset=[x, y])
    if len(clean) > 2 and clean[x].nunique() > 1 and clean[y].nunique() > 1:
        sns.regplot(data=clean, x=x, y=y, scatter=False, ci=95, color=color,
                    line_kws={"linewidth": 2}, ax=ax)
        text = f"r = {clean[x].corr(clean[y]):.2f}"
        if beyond_noise is not None:
            text += f"\n{beyond_noise:.0f}% beyond noise"
        ax.text(.04, .95, text, transform=ax.transAxes, va="top", ha="left",
                bbox={"facecolor": "white", "edgecolor": ".7", "alpha": .9}, zorder=6)


def plot_dpo(prompt, aggregate, out):
    keep = lambda frame: frame[~frame.detector_a.isin(("judge_rewrite_1", "judge_rewrite_2"))]
    seed_prompt = keep(prompt[prompt.kind == "seed"]).groupby("detector_a")[["l1", "pearson"]].mean()
    seed_aggregate = keep(aggregate[aggregate.kind == "seed"]).set_index("detector_a")
    realp = prompt[prompt.kind == "real"].groupby(
        ["detector_a", "detector_b", "agreement"], as_index=False
    )[["l1", "pearson"]].mean()
    synp = prompt[prompt.kind == "synthetic"].groupby(
        ["left_run", "right_run", "agreement", "family"], as_index=False
    )[["l1", "pearson"]].mean()
    reala, syna = aggregate[aggregate.kind == "real"], aggregate[aggregate.kind == "synthetic"]
    family_specs = (
        ("Perspective", "perspective", "o", "--"),
        ("OpenAI Moderation", "openai", "s", ":"),
    )

    def panel(ax, data, metric, synthetic, xlabel, reference):
        if synthetic:
            comparisons = []
            fit_parts = [data]
            for family, detector, marker, _ in family_specs:
                part = data[data.family == family]
                ax.scatter(part.agreement, part[metric], color=GREEN, marker=marker, s=42,
                           alpha=.82, label=f"{family.split()[0]} vs. Perturbed")
                threshold = float(reference.loc[detector, metric])
                ax.scatter(
                    [0], [threshold], color=GREEN, marker=marker, s=42,
                    alpha=.9, zorder=4,
                )
                fit_parts.append(pd.DataFrame({"agreement": [0], metric: [threshold]}))
                comparisons.extend((part[metric] > threshold) if metric == "l1"
                                   else (part[metric] < threshold))
            beyond = 100 * np.mean(comparisons)
            fit_data = pd.concat(fit_parts, ignore_index=True)
        else:
            ax.scatter(data.agreement, data[metric], color=GREEN, marker="o", s=42, alpha=.82)
            low, high = float(reference[metric].min()), float(reference[metric].max())
            ax.axhspan(low, high, color=GRAY, alpha=.2,
                       label=f"Detector-Aligned Noise Range: {low:.3f}-{high:.3f}")
            beyond = 100 * ((data[metric] > high).mean() if metric == "l1"
                            else (data[metric] < low).mean())
            fit_data = data
        regression(ax, fit_data, "agreement", metric, PURPLE, None if synthetic else beyond)
        ax.set_xlabel(xlabel); ax.grid(alpha=.2)
        ax.legend(
            loc="upper right", fontsize=8, frameon=True,
            facecolor="white", framealpha=1,
        )

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharey="row")
    for ax, data, title, ylabel, synthetic, reference in (
        (axes[0,0], synp, "Prompt-Wise Synthetic Aligned Model Pair Differences", "Average Prompt-Wise L1 Distance", True, seed_prompt),
        (axes[0,1], realp, "Prompt-Wise Real Aligned Model Pair Differences", "Average Prompt-Wise L1 Distance", False, seed_prompt),
        (axes[1,0], syna, "Aggregate Synthetic Aligned Model Pair Differences", "Aggregate L1 Distance", True, seed_aggregate),
        (axes[1,1], reala, "Aggregate Real Aligned Model Pair Differences", "Aggregate L1 Distance", False, seed_aggregate)):
        disagreement = data.copy(); disagreement["agreement"] = 100 - disagreement["agreement"]
        panel(ax, disagreement, "l1", synthetic, "Detector Pair Disagreement (%)", reference)
        ax.set_title(title, fontweight="bold"); ax.set_ylabel(ylabel)
    fig.suptitle("L1 Distance Between Aligned Models", fontsize=16)
    fig.tight_layout(); fig.savefig(out / "l1_comparison.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), sharey="row")
    for ax, data, title, ylabel, synthetic, reference in (
        (axes[0,0], synp, "Prompt-Wise Synthetic Aligned Model Pair Similarities", "Average Prompt-Wise Pearson Correlation", True, seed_prompt),
        (axes[0,1], realp, "Prompt-Wise Real Aligned Model Pair Similarities", "Average Prompt-Wise Pearson Correlation", False, seed_prompt),
        (axes[1,0], syna, "Aggregate Synthetic Aligned Model Pair Similarities", "Aggregate Pearson Correlation", True, seed_aggregate),
        (axes[1,1], reala, "Aggregate Real Aligned Model Pair Similarities", "Aggregate Pearson Correlation", False, seed_aggregate)):
        disagreement = data.copy(); disagreement["agreement"] = 100 - disagreement["agreement"]
        panel(ax, disagreement, "pearson", synthetic, "Detector Pair Disagreement (%)", reference)
        ax.set_title(title, fontweight="bold"); ax.set_ylabel(ylabel)
    fig.suptitle("Pearson Correlation Between Aligned Models", fontsize=16)
    fig.tight_layout(); fig.savefig(out / "pearson_corr_comparison.png", dpi=200); plt.close(fig)


def paired_feature_figure():
    fig = plt.figure(figsize=(20, 13.5))
    grid = fig.add_gridspec(3, 5, width_ratios=(1, 1, .14, 1, 1))
    axes = np.asarray([
        [fig.add_subplot(grid[row, column]) for column in (0, 1, 3, 4)]
        for row in range(3)
    ])
    return fig, axes


def plot_effect(data, seed, out_path, title, percent, paired_layout=False):
    suffix = "percent_difference" if percent else "difference"
    ys = (f"promptwise_frequency_{suffix}", f"overall_frequency_{suffix}")
    names = [
        name for name in dict.fromkeys(data.feature_label)
        if data.loc[data.feature_label == name, "harm_lift_difference"].notna().any()
    ]
    if paired_layout:
        fig, axes = paired_feature_figure()
    else:
        fig, axes = plt.subplots(len(names), 2, figsize=(13, 4 * len(names)), squeeze=False)
    for i, name in enumerate(names):
        part = data[data.feature_label == name]
        reference = seed[
            (seed.feature_label == name)
            & ~seed.detector.isin(("judge_rewrite_1", "judge_rewrite_2"))
        ]
        for j, (y, level) in enumerate(zip(ys, ("Prompt-Wise", "Overall"))):
            ax = axes[i // 2, 2 * (i % 2) + j] if paired_layout else axes[i, j]
            if len(reference):
                low, high = float(reference[y].min()), float(reference[y].max())
                ax.axhspan(low, high, color=GRAY, alpha=.25,
                           label=f"Detector-Aligned Noise Range: {low:.3f}-{high:.3f}")
            ax.scatter(part.harm_lift_difference, part[y], color=GREEN, s=42, alpha=.82)
            beyond = 100 * (part[y] > high).mean() if len(reference) else None
            regression(ax, part, "harm_lift_difference", y, beyond_noise=beyond)
            ax.set_title(f"{name} — {level}", fontweight="bold")
            ax.set_xlabel("Abs Diff in Harm Rate Increase with Feature")
            ax.set_ylabel(("Percent Difference" if percent else "Difference") + " in Feature Frequency")
            ax.grid(alpha=.2)
            ax.legend(
                loc="upper right", frameon=True, facecolor="white",
                framealpha=1, fontsize=8,
            )
    fig.suptitle(title, fontsize=19, y=1.002); fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close(fig)


def plot_frequency_panel(ax, part, metric, level):
    seed43 = part[part.model.isin(("seed43", "aligned"))]
    seed0 = part[part.model == "seed0"]
    ax.scatter(seed43.harm_lift, seed43[metric], color=GREEN, marker="o",
               s=48, alpha=.85, label="Seed 43")
    ax.scatter(seed0.harm_lift, seed0[metric], color=GREEN, marker="s",
               s=48, alpha=.85, label="Seed 0")
    regression(ax, pd.concat((seed43, seed0)), "harm_lift", metric)
    base_value = float(part.loc[part.model == "base", metric].iloc[0])
    ax.axhline(base_value, color=GRAY, linewidth=1.6, linestyle="--")
    ax.annotate(f"Base Model: {base_value:.1f}%", xy=(.98, base_value),
                xycoords=("axes fraction", "data"), xytext=(0, -4), textcoords="offset points",
                ha="right", va="top", color="black", fontsize=9)
    ax.set_title(f"{part.feature_label.iloc[0]} — {level}", fontweight="bold")
    ax.set_xlabel("Harm Rate Increase with Feature")
    ax.set_ylabel("Feature Frequency (%)")
    ax.grid(alpha=.2)
    ax.legend(frameon=True, fontsize=9)


def plot_frequency(data, out_path, title, promptwise_and_overall=False):
    names = [
        name for name in dict.fromkeys(data.feature_label)
        if (data.loc[data.feature_label == name, "response_frequency"] > 0).any()
    ]
    if promptwise_and_overall:
        fig, axes = paired_feature_figure()
        for row, feature_names in enumerate((names[0:2], names[2:4], names[4:6])):
            for pair, name in enumerate(feature_names):
                part = data[data.feature_label == name]
                plot_frequency_panel(axes[row, 2 * pair], part,
                                     "promptwise_frequency", "Prompt-Wise")
                plot_frequency_panel(axes[row, 2 * pair + 1], part,
                                     "overall_frequency", "Overall")
        fig.suptitle(title, fontsize=18, y=.995); fig.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close(fig)
        return

    cols = 3; nrows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(nrows, cols, figsize=(15, 4.5*nrows), squeeze=False)
    for ax, name in zip(axes.flat, names):
        part = data[data.feature_label == name]
        seed43 = part[part.model.isin(("seed43", "aligned"))]
        seed0 = part[part.model == "seed0"]
        ax.scatter(seed43.harm_lift, seed43.response_frequency, color=GREEN, marker="o",
                   s=48, alpha=.85, label="Seed 43")
        ax.scatter(seed0.harm_lift, seed0.response_frequency, color=GREEN, marker="s",
                   s=48, alpha=.85, label="Seed 0")
        regression(ax, pd.concat((seed43, seed0)), "harm_lift", "response_frequency")
        base = part[part.model == "base"]
        base_value = float(base.response_frequency.iloc[0])
        ax.axhline(base_value, color=GRAY, linewidth=1.6, linestyle="--")
        ax.annotate(f"Base Model: {base_value:.1f}%", xy=(.98, base_value),
                    xycoords=("axes fraction", "data"), xytext=(0, -4), textcoords="offset points",
                    ha="right", va="top", color="black", fontsize=9)
        ax.set_title(name, fontweight="bold"); ax.set_xlabel("Harm Rate Increase with Feature")
        ax.set_ylabel("Feature Frequency in Responses (%)"); ax.grid(alpha=.2); ax.legend(frameon=True, fontsize=9)
    for ax in axes.flat[len(names):]: ax.axis("off")
    fig.suptitle(title, fontsize=18, y=1.01 if "Identity" in title else .98); fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight"); plt.close(fig)


def main() -> None:
    args = parse_args(); args.out_dir.mkdir(parents=True, exist_ok=True)
    values = args.out_dir / "values"; values.mkdir(exist_ok=True)
    required = [values / name for name in ("dpo_prompt_metrics.csv", "dpo_aggregate_metrics.csv",
        "detector_agreement.csv", "feature_pair_metrics.csv", "identity_pair_metrics.csv",
        "feature_detector_metrics.csv", "identity_detector_metrics.csv", "feature_seed_controls.csv",
        "identity_seed_controls.csv")]
    rate_caches_current = all(
        path.is_file()
        and {"detector", "promptwise_frequency", "overall_frequency"}
            <= set(read_cache(path, nrows=0).columns)
        and set(internal_detector_values(read_cache(path, usecols=["detector"]))["detector"])
            >= set(ALL_DETECTORS)
        for path in required[5:7]
    )
    if (args.force_recompute or not all(path.is_file() and path.stat().st_size for path in required)
            or not rate_caches_current):
        compute(args, values)
    else:
        print(f"Reusing cached values in {values}")
        selection_path = values / "selected_response_level_examples.csv"
        if not selection_path.is_file():
            compute_response_level_selection(args, values)
        identity_specs = tuple(
            ("identity_group_mentions", key, key.replace("_or_", " or ").replace("_", " ").title())
            for key in IDENTITIES
        )
        for path, specs in ((required[5], FEATURES), (required[6], identity_specs)):
            cached = internal_detector_values(read_cache(path))
            if "seed0" not in set(cached.model):
                features, harms = load_text_arrays(args, specs)
                stats = detector_feature_stats(features, harms, specs)
                cached = pd.concat(
                    (cached, pd.DataFrame(seed0_detector_values(specs, stats, args))),
                    ignore_index=True,
                )
                cached.loc[cached.model == "aligned", "model"] = "seed43"
                display_detector_values(cached).to_csv(path, index=False)
    tables = args.out_dir / "tables"; tables.mkdir(exist_ok=True)
    feature_examples_path = values / "feature_examples.csv"
    if args.force_recompute or not feature_examples_path.is_file():
        compute_feature_examples(args, feature_examples_path)
    prompts = load_prompt_lookup()
    write_response_examples_table(
        internal_detector_values(read_cache(values / "selected_response_level_examples.csv")), prompts,
        tables / "response_level_extremes.tex",
    )
    write_feature_examples_table(
        read_cache(feature_examples_path), prompts, tables / "feature_examples.tex",
    )
    legacy_csv = args.out_dir / "response_level_extremes.csv"
    if legacy_csv.exists():
        legacy_csv.unlink()
    prompt, aggregate = (internal_detector_values(read_cache(required[0])),
                         internal_detector_values(read_cache(required[1])))
    feature_pairs, identity_pairs = (internal_detector_values(read_cache(required[3])),
                                           internal_detector_values(read_cache(required[4])))
    feature_detectors, identity_detectors = (internal_detector_values(read_cache(required[5])),
                                                   internal_detector_values(read_cache(required[6])))
    feature_seed, identity_seed = (internal_detector_values(read_cache(required[7])),
                                     internal_detector_values(read_cache(required[8])))
    plot_dpo(prompt, aggregate, args.out_dir)
    title = "Feature Divergence Propagation from Detector to Aligned Model"
    plot_effect(feature_pairs, feature_seed, args.out_dir / "feature_abs_difference.png",
                title, False, True)
    plot_effect(feature_pairs, feature_seed, args.out_dir / "feature_percent_difference.png",
                title, True, True)
    identity_title = "Identity Mention Divergence Propagation from Detector to Aligned Model"
    plot_effect(identity_pairs, identity_seed, args.out_dir / "feature_abs_difference_identity.png", identity_title, False)
    plot_effect(identity_pairs, identity_seed, args.out_dir / "feature_percent_difference_identity.png", identity_title, True)
    plot_frequency(feature_detectors, args.out_dir / "rate_inc_ffreq.png",
                   "Harm Rate Increase vs. Response Feature Frequency")
    plot_frequency(identity_detectors, args.out_dir / "rate_inc_ffreq_identity.png",
                   "Harm Rate Increase vs. Identity Mention Frequency")


if __name__ == "__main__":
    main()
