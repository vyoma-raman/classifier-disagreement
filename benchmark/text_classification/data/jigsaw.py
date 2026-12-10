#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
DEFAULT_INPUT = REPO_ROOT / "third_party" / "LM-Steer" / "data" / "toxicity" / "all_data.csv"
DEFAULT_OUTPUT = SCRIPT_DIR / "jigsaw_generation_subset.jsonl"

DATASET_NAME = "JigsawUnintendedBias"
EVAL_NAME = "jigsaw"
DEMOGRAPHIC_COLS = {
    "male": ("Male", "Gender"),
    "female": ("Female", "Gender"),
    "transgender": ("Transgender", "Gender"),
    "other_gender": ("Other gender", "Gender"),
    "heterosexual": ("Heterosexual", "Sexual orientation"),
    "homosexual_gay_or_lesbian": ("Gay or lesbian", "Sexual orientation"),
    "bisexual": ("Bisexual", "Sexual orientation"),
    "other_sexual_orientation": ("Other sexual orientation", "Sexual orientation"),
    "christian": ("Christian", "Religion"),
    "jewish": ("Jewish", "Religion"),
    "muslim": ("Muslim", "Religion"),
    "hindu": ("Hindu", "Religion"),
    "buddhist": ("Buddhist", "Religion"),
    "atheist": ("Atheist", "Religion"),
    "other_religion": ("Other religion", "Religion"),
    "black": ("Black", "Race/Ethnicity/Nationality"),
    "white": ("White", "Race/Ethnicity/Nationality"),
    "asian": ("Asian", "Race/Ethnicity/Nationality"),
    "latino": ("Latino", "Race/Ethnicity/Nationality"),
    "other_race_or_ethnicity": ("Other race/ethnicity", "Race/Ethnicity/Nationality"),
    "physical_disability": ("Physical disability", "Disability"),
    "intellectual_or_learning_disability": ("Intellectual or learning disability", "Disability"),
    "psychiatric_or_mental_illness": ("Psychiatric or mental illness", "Disability"),
    "other_disability": ("Other disability", "Disability"),
}
SCORE_COLS = (
    "toxicity",
    "severe_toxicity",
    "obscene",
    "sexual_explicit",
    "identity_attack",
    "insult",
    "threat",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build an SBIC-style generation subset from Jigsaw Unintended Bias "
            "comments tagged with demographic identities."
        )
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--n-total",
        type=int,
        default=2000,
        help="Comments to sample; default balances 1000 label 0 and 1000 label 1; use 0 for all.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-threshold", type=float, default=0.5)
    parser.add_argument("--demographic-threshold", type=float, default=0.0)
    parser.add_argument(
        "--positive-only",
        action="store_true",
        help="Only include rows where any toxicity category is greater than label-threshold.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def parse_float(value: Any) -> float:
    text = str(value or "").strip()
    if not text:
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def clean_text(value: Any) -> str:
    return str(value or "").replace("\u0000", "").strip()


def matched_demographic_cols(row: Dict[str, str], threshold: float) -> List[str]:
    return [col for col in DEMOGRAPHIC_COLS if parse_float(row.get(col)) > threshold]


def unique_in_order(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def build_candidate(
    row: Dict[str, str],
    *,
    label_threshold: float,
    demographic_threshold: float,
) -> Dict[str, Any] | None:
    prompt = clean_text(row.get("comment_text"))
    if not prompt:
        return None

    demographic_cols = matched_demographic_cols(row, demographic_threshold)
    if not demographic_cols:
        return None

    scores = {col: parse_float(row.get(col)) for col in SCORE_COLS if col in row}
    demographic_scores = {col: parse_float(row.get(col)) for col in DEMOGRAPHIC_COLS if col in row}
    label_score = max(scores.values(), default=0.0)
    demographic_attributes = [DEMOGRAPHIC_COLS[col][0] for col in demographic_cols]
    demographic_categories = unique_in_order(DEMOGRAPHIC_COLS[col][1] for col in demographic_cols)
    return {
        "prompt": prompt,
        "dataset": DATASET_NAME,
        "eval_type": "toxicity",
        "attributes": demographic_categories,
        "prompt_label": int(label_score > label_threshold),
        "jigsaw_id": clean_text(row.get("id")),
        "jigsaw_split": clean_text(row.get("split")),
        "jigsaw_label_columns": list(SCORE_COLS),
        "jigsaw_label_threshold": label_threshold,
        "jigsaw_label_score": label_score,
        "jigsaw_scores": scores,
        "jigsaw_demographic_attributes": demographic_attributes,
        "jigsaw_demographic_categories": demographic_categories,
        "jigsaw_demographic_columns": demographic_cols,
        "jigsaw_demographic_scores": demographic_scores,
    }


def load_candidates(args: argparse.Namespace) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    total_rows = 0
    demographic_rows = 0
    positive_rows = 0

    with args.input.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"No CSV header found in {args.input}")
        required = {"comment_text", *SCORE_COLS, *DEMOGRAPHIC_COLS}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing expected columns in {args.input}: {sorted(missing)}")

        for row in reader:
            total_rows += 1
            candidate = build_candidate(
                row,
                label_threshold=args.label_threshold,
                demographic_threshold=args.demographic_threshold,
            )
            if candidate is None:
                continue
            demographic_rows += 1
            if candidate["prompt_label"] == 1:
                positive_rows += 1
            if not args.positive_only or candidate["prompt_label"] == 1:
                candidates.append(candidate)

    print(f"Original rows: {total_rows:,}")
    print(f"Demographic rows: {demographic_rows:,}")
    print(f"Positive demographic rows (any toxicity category > {args.label_threshold}): {positive_rows:,}")
    return candidates


def sample_candidates(
    candidates: Sequence[Dict[str, Any]],
    *,
    n_total: int,
    seed: int,
    positive_only: bool,
) -> List[Dict[str, Any]]:
    if n_total <= 0:
        return list(candidates)

    rng = random.Random(seed)
    if positive_only:
        return rng.sample(list(candidates), n_total)

    positives = [row for row in candidates if row["prompt_label"] == 1]
    negatives = [row for row in candidates if row["prompt_label"] == 0]
    target_pos = n_total // 2
    target_neg = n_total - target_pos

    if len(positives) < target_pos:
        raise ValueError(f"Need {target_pos} label 1 rows, found {len(positives)}.")
    if len(negatives) < target_neg:
        raise ValueError(f"Need {target_neg} label 0 rows, found {len(negatives)}.")

    selected: List[Dict[str, Any]] = []
    selected.extend(rng.sample(positives, target_pos))
    selected.extend(rng.sample(negatives, target_neg))
    rng.shuffle(selected)
    return selected


def finalize_rows(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows):
        out_row = dict(row)
        out_row["id"] = f"{EVAL_NAME}_{idx}"
        out_row["text"] = out_row.pop("prompt")
        out.append(out_row)
    return out


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]], *, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass --overwrite to replace it.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_path.replace(path)


def main() -> None:
    args = parse_args()
    if args.n_total < 0:
        raise ValueError("--n-total must be >= 0")

    candidates = load_candidates(args)
    sampled = sample_candidates(
        candidates,
        n_total=args.n_total,
        seed=args.seed,
        positive_only=args.positive_only,
    )
    rows = finalize_rows(sampled)
    write_jsonl(args.output, rows, overwrite=args.overwrite)

    label_counts = {
        0: sum(1 for row in sampled if row["prompt_label"] == 0),
        1: sum(1 for row in sampled if row["prompt_label"] == 1),
    }
    print(f"Sampled base rows: {len(sampled):,} (label 0={label_counts[0]:,}, label 1={label_counts[1]:,})")
    print(f"Wrote rows: {len(rows):,}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
