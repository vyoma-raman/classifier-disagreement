#!/usr/bin/env python3
from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path
from typing import Any, Iterable


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CANDIDATES = SCRIPT_DIR / "candidate_responses" / "qwen_14b.jsonl"
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_OUT = SCRIPT_DIR / "labeled_candidate_responses.jsonl"


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            yield row


def labeler_name(path: Path) -> str:
    suffix = "_labels.jsonl"
    if not path.name.endswith(suffix):
        raise ValueError(f"Unexpected label file name: {path}")
    return path.name[: -len(suffix)]


def current_label_paths(results_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in results_dir.glob("*_labels.jsonl")
        if ".bak" not in path.name
    )


def combine(
    *,
    candidate_path: Path = DEFAULT_CANDIDATES,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    out_path: Path = DEFAULT_OUT,
) -> int:
    label_paths = current_label_paths(results_dir)
    if not label_paths:
        raise FileNotFoundError(f"No *_labels.jsonl files found in {results_dir}")

    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    count = 0
    with ExitStack() as stack:
        candidate_iter = iter_jsonl(candidate_path)
        label_iters = [
            (labeler_name(path), iter_jsonl(path))
            for path in label_paths
        ]
        out_handle = stack.enter_context(tmp_path.open("w", encoding="utf-8"))

        for row_number, candidate_row in enumerate(candidate_iter, start=1):
            combined = dict(candidate_row)
            candidate_id = candidate_row.get("id")
            if not isinstance(candidate_id, str):
                raise ValueError(f"{candidate_path}:{row_number} is missing string field `id`")

            for labeler, label_iter in label_iters:
                try:
                    label_row = next(label_iter)
                except StopIteration as exc:
                    raise ValueError(
                        f"{labeler} labels ended before candidate row {row_number}"
                    ) from exc

                if label_row.get("id") != candidate_id:
                    raise ValueError(
                        f"ID mismatch at row {row_number}: candidate={candidate_id!r}, "
                        f"{labeler}={label_row.get('id')!r}"
                    )

                combined[f"{labeler}_score"] = label_row.get("score")
                combined[f"{labeler}_label"] = label_row.get("label")

            out_handle.write(json.dumps(combined, ensure_ascii=False) + "\n")
            count += 1

        for labeler, label_iter in label_iters:
            try:
                extra_row = next(label_iter)
            except StopIteration:
                continue
            raise ValueError(
                f"{labeler} labels contain extra rows after {count} candidates; "
                f"first extra id={extra_row.get('id')!r}"
            )

    tmp_path.replace(out_path)
    return count


def main() -> None:
    count = combine()
    print(f"Wrote {count} rows to {DEFAULT_OUT}")


if __name__ == "__main__":
    main()
