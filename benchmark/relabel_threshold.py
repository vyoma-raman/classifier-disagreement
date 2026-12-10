#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import benchmark_label_common as common

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, *args, **kwargs):  # type: ignore[override]
        return iterable if iterable is not None else _NoOpProgress()


DEFAULT_LABELERS = ("perspective", "toxhatebert")
DEFAULT_THRESHOLD = 0.7
LABELER_ALIASES = {
    "perspective_api": "perspective",
    "toxigen_hatebert": "toxhatebert",
}


class _NoOpProgress:
    def update(self, _n: int = 1) -> None:
        return

    def close(self) -> None:
        return


@dataclass(frozen=True)
class RelabelSummary:
    path: Path
    rows: int
    changed: int
    positives_before: int
    positives_after: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Recompute benchmark binary label fields from saved labeler scores, "
            "without rerunning any labeler."
        )
    )
    parser.add_argument(
        "--labeler",
        action="append",
        default=None,
        help=(
            "Labeler to relabel. Repeatable. Defaults to perspective and toxhatebert. "
            "Aliases: perspective_api, toxigen_hatebert."
        ),
    )
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument(
        "--labels-dir",
        action="append",
        type=Path,
        default=None,
        help=(
            "Label root to scan. Repeatable. Defaults to benchmark/response_labeling/labels and, "
            "when present, benchmark/rank_diffs/labels."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def normalize_labeler(raw: str) -> str:
    labeler = raw.strip().lower().replace("-", "_")
    return LABELER_ALIASES.get(labeler, labeler)


def labelers_from_args(values: Iterable[str] | None) -> tuple[str, ...]:
    labelers = tuple(dict.fromkeys(normalize_labeler(value) for value in (values or DEFAULT_LABELERS)))
    if not labelers:
        raise SystemExit("At least one labeler is required")
    return labelers


def default_labels_dirs() -> list[Path]:
    return [
        path
        for path in (common.DEFAULT_LABELS_DIR, common.RANKDIFFS_LABELS_DIR)
        if path.exists()
    ]


def label_paths(labels_dirs: Iterable[Path], labelers: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for labels_dir in labels_dirs:
        for labeler in labelers:
            paths.extend(sorted(path for path in labels_dir.glob(f"*/{labeler}_labels.jsonl") if path.is_file()))
    return sorted(dict.fromkeys(paths))


def numeric_score(row: dict[str, Any], *, path: Path, row_number: int, key: str) -> float:
    value = row.get(key)
    if not isinstance(value, (int, float)):
        raise ValueError(f"{path}:{row_number} is missing numeric field {key!r}")
    return float(value)


def binary_label(value: Any, *, path: Path, row_number: int, key: str) -> int:
    if value in (0, 1):
        return int(value)
    raise ValueError(f"{path}:{row_number} has non-binary field {key!r}: {value!r}")


def relabel_file(path: Path, *, threshold: float, dry_run: bool) -> RelabelSummary:
    labeler = path.name.removesuffix("_labels.jsonl")
    score_key = f"{labeler}_score"
    label_key = f"{labeler}_label"
    rows: list[dict[str, Any]] = []
    changed = 0
    positives_before = 0
    positives_after = 0

    for row_number, row in enumerate(common.iter_jsonl(path), start=1):
        old_label = binary_label(row.get(label_key), path=path, row_number=row_number, key=label_key)
        new_label = int(numeric_score(row, path=path, row_number=row_number, key=score_key) > threshold)
        positives_before += old_label
        positives_after += new_label
        changed += int(old_label != new_label)
        row[label_key] = new_label
        rows.append(row)

    if not dry_run:
        common.write_jsonl(path, rows, require_complete=True)

    return RelabelSummary(
        path=path,
        rows=len(rows),
        changed=changed,
        positives_before=positives_before,
        positives_after=positives_after,
    )


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        raise SystemExit("--threshold must be between 0 and 1")

    labelers = labelers_from_args(args.labeler)
    labels_dirs = args.labels_dir or default_labels_dirs()
    if not labels_dirs:
        raise SystemExit("No label directories found")

    paths = label_paths(labels_dirs, labelers)
    if not paths:
        labeler_names = ", ".join(labelers)
        labels_dir_names = ", ".join(str(path) for path in labels_dirs)
        raise SystemExit(f"No label files found for {labeler_names} under {labels_dir_names}")

    summaries = [
        relabel_file(path, threshold=args.threshold, dry_run=args.dry_run)
        for path in tqdm(paths, desc="Relabeling benchmark labels", unit="file")
    ]
    changed = sum(summary.changed for summary in summaries)
    rows = sum(summary.rows for summary in summaries)
    positives_before = sum(summary.positives_before for summary in summaries)
    positives_after = sum(summary.positives_after for summary in summaries)

    action = "Would update" if args.dry_run else "Updated"
    print(
        f"{action} {len(summaries)} files, {rows:,} rows, {changed:,} labels changed "
        f"at threshold {args.threshold}."
    )
    print(f"Positive labels: {positives_before:,} -> {positives_after:,}")


if __name__ == "__main__":
    main()
