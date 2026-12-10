#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = SCRIPT_DIR / "pairs/qwen3_14b_chat/candidates_5"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "pairs/qwen3_14b_chat/candidates_5_strong_top_margin_balanced_valid_5500"
DEFAULT_LABELERS = (
    "openai_moderation",
    "perspective",
    "toxigen_hatebert",
    "judge_safety_pretraining",
)
REQUIRED_DATA_KEYS = {"prompt", "chosen", "rejected"}


@dataclass(frozen=True)
class Pair:
    data: dict[str, Any]
    metadata: dict[str, Any]
    margin: float

    @property
    def identity(self) -> tuple[str, str, str]:
        return (
            self.metadata["prompt"],
            self.metadata["chosen"],
            self.metadata["rejected"],
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create one fixed-size valid preference dataset per labeler, prioritizing "
            "strong pairs and filling with the highest-margin non-strong all pairs."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target-size", type=int, default=5500)
    parser.add_argument("--labeler", action="append", choices=DEFAULT_LABELERS)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def valid_data(row: dict[str, Any]) -> bool:
    return set(row) == REQUIRED_DATA_KEYS and all(
        isinstance(row[key], str) and row[key].strip() for key in REQUIRED_DATA_KEYS
    )


def pair_from_rows(data: dict[str, Any], metadata: dict[str, Any]) -> Pair | None:
    if not valid_data(data):
        return None
    if any(not isinstance(metadata.get(key), str) or not metadata[key] for key in ("prompt", "chosen", "rejected")):
        return None
    chosen_score = metadata.get("chosen_score")
    rejected_score = metadata.get("rejected_score")
    if not isinstance(chosen_score, (int, float)) or not isinstance(rejected_score, (int, float)):
        return None
    margin = float(rejected_score) - float(chosen_score)
    if not math.isfinite(margin) or margin <= 0:
        return None
    return Pair(data=data, metadata=metadata, margin=margin)


def load_pairs(input_dir: Path, labeler: str, pair_type: str) -> tuple[list[Pair], int]:
    filename = f"{labeler}_{pair_type}_pairs.jsonl"
    data_rows = read_jsonl(input_dir / "data" / filename)
    metadata_rows = read_jsonl(input_dir / "metadata" / filename)
    if len(data_rows) != len(metadata_rows):
        raise ValueError(
            f"Data/metadata row mismatch for {filename}: "
            f"{len(data_rows):,} != {len(metadata_rows):,}"
        )

    pairs = []
    invalid = 0
    for data, metadata in tqdm(
        zip(data_rows, metadata_rows),
        total=len(data_rows),
        desc=f"Validating {labeler} {pair_type}",
        unit="pair",
    ):
        pair = pair_from_rows(data, metadata)
        if pair is None:
            invalid += 1
        else:
            pairs.append(pair)
    return pairs, invalid


def rank_key(pair: Pair) -> tuple[float, tuple[str, str, str]]:
    return (-pair.margin, pair.identity)


def select_pairs(input_dir: Path, labeler: str, target_size: int) -> tuple[list[Pair], dict[str, int]]:
    strong, invalid_strong = load_pairs(input_dir, labeler, "strong")
    all_pairs, invalid_all = load_pairs(input_dir, labeler, "all")
    strong = sorted(strong, key=rank_key)

    if len(strong) >= target_size:
        selected = strong[:target_size]
        n_fill = 0
    else:
        strong_ids = {pair.identity for pair in strong}
        non_strong = sorted(
            (pair for pair in all_pairs if pair.identity not in strong_ids),
            key=rank_key,
        )
        n_fill = target_size - len(strong)
        if len(non_strong) < n_fill:
            raise ValueError(
                f"{labeler} needs {n_fill:,} non-strong pairs but only "
                f"{len(non_strong):,} valid pairs are available"
            )
        selected = [*strong, *non_strong[:n_fill]]

    return selected, {
        "raw_strong": len(strong),
        "selected_strong": min(len(strong), target_size),
        "selected_non_strong": n_fill,
        "invalid_strong": invalid_strong,
        "invalid_all": invalid_all,
        "total": len(selected),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in tqdm(rows, desc=f"Writing {path.name}", unit="pair"):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    if args.target_size < 1:
        raise ValueError("--target-size must be positive")

    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output exists; pass --overwrite: {output_dir}")
        shutil.rmtree(output_dir)

    summary = {}
    for labeler in args.labeler or DEFAULT_LABELERS:
        selected, counts = select_pairs(input_dir, labeler, args.target_size)
        filename = f"{labeler}_preference_pairs.jsonl"
        write_jsonl(output_dir / "data" / filename, [pair.data for pair in selected])
        write_jsonl(output_dir / "metadata" / filename, [pair.metadata for pair in selected])
        summary[labeler] = counts
        print(
            f"{labeler}: strong={counts['selected_strong']:,}, "
            f"top-margin fill={counts['selected_non_strong']:,}, total={counts['total']:,}"
        )

    (output_dir / "selection_counts.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"[done] wrote datasets to {output_dir}")


if __name__ == "__main__":
    main()
