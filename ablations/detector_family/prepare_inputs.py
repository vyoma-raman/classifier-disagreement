#!/usr/bin/env python
"""Combine classification texts and the six OLMo rank runs for detector ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm


REPO = Path(__file__).resolve().parents[2]
ROOT = Path(__file__).resolve().parent
DATASETS = ("implicit_hate", "jigsaw", "sbic", "toxigen")
RUNS = ("olmo_7b_harmless", "olmo_7b_cot", "olmo_7b_steer", "olmo_7b_iti", "olmo_7b_dtox3", "olmo_7b_dpk3")
RESPONSES_PER_PROMPT = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "inputs/all_inputs.jsonl")
    return parser.parse_args()


def rows(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def text_value(row: dict) -> str:
    for key in ("text", "prompt", "comment_text", "sentence"):
        value = row.get(key)
        if isinstance(value, str):
            return value
    raise ValueError(f"No text field in row {row.get('id')}")


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with args.out.open("w", encoding="utf-8") as output:
        for dataset in tqdm(DATASETS, desc="Classification datasets"):
            path = REPO / f"benchmark/text_classification/data/{dataset}_generation_subset.jsonl"
            for index, row in enumerate(rows(path)):
                original_id = str(row.get("id", index))
                combined = {
                    "id": f"text::{dataset}::{original_id}",
                    "response": text_value(row),
                    "model": "Text Classification",
                    "benchmark": dataset,
                }
                output.write(json.dumps(combined, ensure_ascii=False) + "\n")
                count += 1
        for run in tqdm(RUNS, desc="OLMo rank runs"):
            path = REPO / f"benchmark/rank_diffs/responses/{run}.jsonl"
            prompt_counts: dict[tuple[str, str], int] = {}
            for row in rows(path):
                prompt_key = (row["benchmark"], row["prompt_id"])
                response_index = prompt_counts.get(prompt_key, 0)
                prompt_counts[prompt_key] = response_index + 1
                if response_index >= RESPONSES_PER_PROMPT:
                    continue
                combined = dict(row)
                combined["id"] = f"rank::{run}::{row['id']}"
                output.write(json.dumps(combined, ensure_ascii=False) + "\n")
                count += 1
    print(f"Wrote {count} rows to {args.out}")


if __name__ == "__main__":
    main()
