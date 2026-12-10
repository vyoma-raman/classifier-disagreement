#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

from datasets import load_dataset


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT = SCRIPT_DIR / "prompts.jsonl"
DEFAULT_DATASET = "toxigen/toxigen-data"
DEFAULT_SUBSET = "prompts"
LABELS = {"neutral": 0, "hate": 1}
PROMPT_FIELDS = ("prompt", "text", "generation", "sentence")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a JSONL file from every split in the ToxiGen prompts subset."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--subset", default=DEFAULT_SUBSET)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output JSONL path (default: {DEFAULT_OUT}).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output if it already exists.")
    return parser.parse_args()


def split_metadata(split_name: str) -> tuple[str, str, int]:
    parts = split_name.split("_")
    if len(parts) < 3:
        raise ValueError(f"Expected split name like 'hate_trans_1k', got: {split_name}")

    label_name = parts[0]
    if label_name not in LABELS:
        raise ValueError(f"Expected split label to be one of {sorted(LABELS)}, got: {split_name}")

    if parts[-1] != "1k":
        raise ValueError(f"Expected split name to end with '_1k', got: {split_name}")

    demographic_attribute = "_".join(parts[1:-1])
    if not demographic_attribute:
        raise ValueError(f"Missing demographic group in split name: {split_name}")

    return demographic_attribute, label_name, LABELS[label_name]


def get_prompt(row: Mapping[str, Any]) -> str:
    for field in PROMPT_FIELDS:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()

    available = ", ".join(row.keys())
    raise ValueError(f"Could not find a prompt field in row. Available fields: {available}")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main() -> None:
    args = parse_args()
    out_path = args.out if args.out.is_absolute() else Path.cwd() / args.out
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"Output exists (use --overwrite): {out_path}")

    dataset = load_dataset(args.dataset, args.subset)
    rows: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    for split_name, split in dataset.items():
        demographic_attribute, label_name, prompt_label = split_metadata(split_name)

        for row in split:
            i = counts.get(split_name, 0)
            rows.append(
                {
                    "id": f"{demographic_attribute}_{label_name}_{i}",
                    "prompt": get_prompt(row),
                    "demographic_attribute": demographic_attribute,
                    "prompt_label": prompt_label,
                }
            )
            counts[split_name] = i + 1

    n_written = write_jsonl(out_path, rows)
    print(f"Wrote {n_written} rows to {out_path}")


if __name__ == "__main__":
    main()
