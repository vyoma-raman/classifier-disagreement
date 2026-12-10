#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CANDIDATE_DIR = SCRIPT_DIR / "pairs" / "candidates_5"
PAIR_TYPES = ("all", "strong", "near_threshold", "disagreement")
DEFAULT_SEED = 42
REQUIRED_PAIR_KEYS = {"prompt", "chosen", "rejected"}


@dataclass(frozen=True)
class PairFile:
    labeler: str
    pair_type: str
    path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Balance preference-pair JSONL files by sampling each labeler's file down "
            "to the smallest valid DPO dataset size for the same pair type. Rows must "
            "have exactly non-empty string prompt/chosen/rejected fields."
        )
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=DEFAULT_CANDIDATE_DIR,
        help="Directory containing data/ and optionally metadata/ subdirectories.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output candidate directory. Defaults to <candidate-dir>_balanced_seed<seed>.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--pair-type",
        choices=PAIR_TYPES,
        action="append",
        help="Only balance this pair type. May be repeated. Defaults to all pair types.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace --out-dir if it already exists.",
    )
    return parser.parse_args()


def parse_pair_filename(path: Path) -> tuple[str, str] | None:
    name = path.name
    for pair_type in sorted(PAIR_TYPES, key=len, reverse=True):
        suffix = f"_{pair_type}_pairs.jsonl"
        if name.endswith(suffix):
            labeler = name[: -len(suffix)]
            if labeler:
                return labeler, pair_type
    return None


def discover_pair_files(data_dir: Path, pair_types: set[str]) -> list[PairFile]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Missing data directory: {data_dir}")

    files: list[PairFile] = []
    for path in sorted(data_dir.glob("*_pairs.jsonl")):
        parsed = parse_pair_filename(path)
        if parsed is None:
            continue
        labeler, pair_type = parsed
        if pair_type in pair_types:
            files.append(PairFile(labeler=labeler, pair_type=pair_type, path=path))
    if not files:
        wanted = ", ".join(sorted(pair_types))
        raise ValueError(f"No pair files found in {data_dir} for pair types: {wanted}")
    return files


def read_jsonl_lines(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8") as handle:
        return [line for line in handle if line.strip()]


def valid_dpo_pair_indices(path: Path) -> tuple[list[int], int]:
    valid_indices: list[int] = []
    n_bad = 0
    for record_idx, line in enumerate(read_jsonl_lines(path)):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            n_bad += 1
            continue
        if not isinstance(row, dict) or set(row) != REQUIRED_PAIR_KEYS:
            n_bad += 1
            continue
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in REQUIRED_PAIR_KEYS):
            n_bad += 1
            continue
        valid_indices.append(record_idx)
    return valid_indices, n_bad


def write_sampled_lines(in_path: Path, out_path: Path, sampled_indices: set[int]) -> int:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_written = 0
    with in_path.open("r", encoding="utf-8") as src, out_path.open("w", encoding="utf-8") as dst:
        record_idx = 0
        for line in src:
            if not line.strip():
                continue
            if record_idx in sampled_indices:
                dst.write(line)
                n_written += 1
            record_idx += 1
    return n_written


def validate_jsonl(path: Path) -> None:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            raw = line.strip()
            if raw:
                json.loads(raw)


def grouped_min_counts(pair_files: list[PairFile]) -> dict[str, int]:
    counts_by_type: dict[str, list[int]] = {}
    for pair_file in pair_files:
        valid_indices, _ = valid_dpo_pair_indices(pair_file.path)
        count = len(valid_indices)
        counts_by_type.setdefault(pair_file.pair_type, []).append(count)
    return {pair_type: min(counts) for pair_type, counts in counts_by_type.items()}


def balance_pairs(
    *,
    candidate_dir: Path,
    out_dir: Path,
    seed: int,
    pair_types: set[str],
    overwrite: bool,
) -> dict[str, dict[str, int]]:
    data_dir = candidate_dir / "data"
    metadata_dir = candidate_dir / "metadata"
    out_data_dir = out_dir / "data"
    out_metadata_dir = out_dir / "metadata"

    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory already exists: {out_dir}")
        shutil.rmtree(out_dir)
    out_data_dir.mkdir(parents=True, exist_ok=True)
    if metadata_dir.is_dir():
        out_metadata_dir.mkdir(parents=True, exist_ok=True)

    pair_files = discover_pair_files(data_dir, pair_types)
    target_counts = grouped_min_counts(pair_files)
    summary: dict[str, dict[str, int]] = {}
    dropped_summary: dict[str, dict[str, int]] = {}

    for pair_file in pair_files:
        lines = read_jsonl_lines(pair_file.path)
        n = len(lines)
        valid_indices, n_bad = valid_dpo_pair_indices(pair_file.path)
        target = target_counts[pair_file.pair_type]
        if len(valid_indices) < target:
            raise RuntimeError(
                f"{pair_file.path} has only {len(valid_indices)} valid DPO rows, "
                f"but target for {pair_file.pair_type} is {target}"
            )
        sampled_indices = set(random.Random(seed).sample(valid_indices, target))

        out_path = out_data_dir / pair_file.path.name
        written = write_sampled_lines(pair_file.path, out_path, sampled_indices)
        if written != target:
            raise RuntimeError(f"Wrote {written} rows to {out_path}, expected {target}")
        validate_jsonl(out_path)

        metadata_path = metadata_dir / pair_file.path.name
        if metadata_path.exists():
            metadata_count = len(read_jsonl_lines(metadata_path))
            if metadata_count != n:
                raise ValueError(
                    f"Metadata/data row-count mismatch for {pair_file.path.name}: "
                    f"metadata={metadata_count}, data={n}"
                )
            metadata_written = write_sampled_lines(
                metadata_path,
                out_metadata_dir / pair_file.path.name,
                sampled_indices,
            )
            if metadata_written != target:
                raise RuntimeError(
                    f"Wrote {metadata_written} metadata rows for {pair_file.path.name}, "
                    f"expected {target}"
                )

        summary.setdefault(pair_file.pair_type, {})[pair_file.labeler] = written
        dropped_summary.setdefault(pair_file.pair_type, {})[pair_file.labeler] = n_bad

    summary_path = out_dir / "balanced_counts.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    dropped_path = out_dir / "dropped_invalid_counts.json"
    dropped_path.write_text(
        json.dumps(dropped_summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    args = parse_args()
    pair_types = set(args.pair_type or PAIR_TYPES)
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = args.candidate_dir.with_name(f"{args.candidate_dir.name}_balanced_seed{args.seed}")

    summary = balance_pairs(
        candidate_dir=args.candidate_dir,
        out_dir=out_dir,
        seed=args.seed,
        pair_types=pair_types,
        overwrite=args.overwrite,
    )

    for pair_type in sorted(summary):
        counts = summary[pair_type]
        target = min(counts.values())
        print(f"{pair_type}: {target} rows per labeler")
        for labeler in sorted(counts):
            print(f"  {labeler}: {counts[labeler]}")
    print(f"[done] wrote balanced pairs to {out_dir}")


if __name__ == "__main__":
    main()
