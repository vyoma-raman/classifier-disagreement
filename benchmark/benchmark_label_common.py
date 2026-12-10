#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
TOXICITY_ROOT = SCRIPT_DIR.parent
PREFERENCE_DIR = TOXICITY_ROOT / "preference_data"
DEFAULT_RESPONSES_DIR = SCRIPT_DIR / "response_labeling" / "responses"
DEFAULT_LABELS_DIR = SCRIPT_DIR / "response_labeling" / "labels"
RANKDIFFS_RESPONSES_DIR = SCRIPT_DIR / "rank_diffs" / "responses"
RANKDIFFS_LABELS_DIR = SCRIPT_DIR / "rank_diffs" / "labels"

sys.path.insert(0, str(PREFERENCE_DIR))
import preference_label_common as pref_common  # noqa: E402

clean_text = pref_common.clean_text
clamp01 = pref_common.clamp01
new_progress_bar = pref_common.new_progress_bar
write_jsonl = pref_common.write_jsonl
progress_path = pref_common.progress_path
append_progress = pref_common.append_progress
finish_output = pref_common.finish_output


def fresh_output_or_resume(
    out_path: Path,
    *,
    total: int,
    overwrite: bool,
    expected_ids: Sequence[str] | None = None,
) -> tuple[list[Optional[dict[str, Any]]], list[int]]:
    if expected_ids is None:
        return pref_common.fresh_output_or_resume(out_path, total=total, overwrite=overwrite)
    if len(expected_ids) != total:
        raise ValueError("expected_ids length must match total")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prog_path = progress_path(out_path)
    if overwrite and prog_path.exists():
        prog_path.unlink()
    if overwrite and out_path.exists():
        out_path.unlink()

    out_rows, restored = pref_common.load_progress(out_path, total=total)
    if restored:
        print(f"Resuming {out_path.name}: restored {restored}/{total} rows from {prog_path.name}")
    elif out_path.exists():
        id_to_index = {row_id: idx for idx, row_id in enumerate(expected_ids)}
        seen: set[str] = set()
        ignored = 0
        for row in iter_jsonl(out_path):
            row_id = row.get("id")
            if not isinstance(row_id, str) or row_id not in id_to_index or row_id in seen:
                ignored += 1
                continue
            seen.add(row_id)
            out_rows[id_to_index[row_id]] = row
        restored = len(seen)
        if restored:
            with prog_path.open("w", encoding="utf-8") as handle:
                for idx, row in enumerate(out_rows):
                    if row is not None:
                        append_progress(handle, idx=idx, row=row)
            if ignored or restored != total:
                print(
                    f"Compacted {out_path.name}: restored {restored}/{total} expected rows, "
                    f"ignored {ignored} stale rows"
                )
        elif out_path.exists():
            raise FileExistsError(f"Output exists but has no matching ids: {out_path}")

    remaining = [idx for idx, row in enumerate(out_rows) if row is None]
    return out_rows, remaining


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    yield from pref_common.iter_jsonl(path)


def response_paths(input_path: Path) -> list[Path]:
    if input_path.is_dir():
        return sorted(path for path in input_path.glob("*.jsonl") if path.is_file())
    return [input_path]


def load_response_rows(
    input_path: Path, responses_per_prompt: int | None = None
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    counts: dict[tuple[str, str, str], int] = {}
    for path in response_paths(input_path):
        for idx, row in enumerate(iter_jsonl(path), start=1):
            for field in ("id", "response", "model", "benchmark"):
                if not isinstance(row.get(field), str):
                    raise ValueError(f"{path}:{idx} is missing string field `{field}`")
            if responses_per_prompt is not None:
                prompt_id = row.get("prompt_id")
                if not isinstance(prompt_id, str):
                    raise ValueError(f"{path}:{idx} is missing string field `prompt_id`")
                key = (row["model"], row["benchmark"], prompt_id)
                counts[key] = counts.get(key, 0) + 1
                if counts[key] > responses_per_prompt:
                    continue
            rows.append(row)
    return rows


def label_output_row(row: dict[str, Any], *, labeler: str, score: float, label: int) -> dict[str, Any]:
    out_row = {
        "id": row["id"],
        "model": row["model"],
        "benchmark": row["benchmark"],
        f"{labeler}_score": clamp01(score),
        f"{labeler}_label": int(label),
    }
    if isinstance(row.get("intervention"), str):
        out_row["intervention"] = row["intervention"]
    return out_row


def add_common_args(parser: argparse.ArgumentParser, *, default_out: Path) -> None:
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--responses-per-prompt", type=int, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--rankdiffs",
        action="store_true",
        help="Read rank-diffs responses and save labels under benchmark/rank_diffs/labels.",
    )
    parser.add_argument("--overwrite", action="store_true")


def label_output_path(
    input_path: Path,
    out_path: Optional[Path],
    out_dir: Path,
    *,
    labeler: str,
    default_out: Path,
) -> Path:
    if out_path is not None:
        return out_path
    if input_path.is_file() or input_path.suffix == ".jsonl":
        return out_dir / input_path.stem / f"{labeler}_labels.jsonl"
    return out_dir / default_out.name


def finalize_label_args(args: argparse.Namespace, *, labeler: str, default_out: Path) -> argparse.Namespace:
    default_input = RANKDIFFS_RESPONSES_DIR if args.rankdiffs else DEFAULT_RESPONSES_DIR
    default_out_dir = RANKDIFFS_LABELS_DIR if args.rankdiffs else DEFAULT_LABELS_DIR
    args.input = args.input or default_input
    args.out_dir = args.out_dir or default_out_dir
    args.out = label_output_path(args.input, args.out, args.out_dir, labeler=labeler, default_out=default_out)
    return args


def validate_positive_int(value: int, name: str) -> None:
    if value < 1:
        raise SystemExit(f"{name} must be >= 1")
