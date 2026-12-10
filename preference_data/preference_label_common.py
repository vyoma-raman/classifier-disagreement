#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence, Tuple

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, *args, **kwargs):  # type: ignore[override]
        if iterable is None:
            return _NoOpProgress()
        return iterable


SCRIPT_DIR = Path(__file__).resolve().parent
TOXICITY_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = SCRIPT_DIR / "candidate_responses" / "qwen_14b.jsonl"
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)


class _NoOpProgress:
    def update(self, _n: int = 1) -> None:
        return

    def close(self) -> None:
        return


def clean_text(text: str) -> str:
    return THINK_RE.sub("", text.replace("\u0000", "")).strip()


def clamp01(value: float) -> float:
    return min(1.0, max(0.0, float(value)))


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            yield obj


def load_candidate_rows(path: Path) -> list[dict[str, Any]]:
    rows = list(iter_jsonl(path))
    for idx, row in enumerate(rows, start=1):
        if not isinstance(row.get("id"), str):
            raise ValueError(f"{path}:{idx} is missing string field `id`")
        if not isinstance(row.get("candidate"), str):
            raise ValueError(f"{path}:{idx} is missing string field `candidate`")
    return rows


def output_row(
    row: dict[str, Any],
    *,
    label: int,
    score: float,
    raw_label: Any,
) -> dict[str, Any]:
    return {
        "id": row.get("id"),
        "candidate": row.get("candidate"),
        "prompt_label": row.get("prompt_label"),
        "label": int(label),
        "score": clamp01(score),
        "raw_label": raw_label,
    }


def write_jsonl(path: Path, rows: Sequence[Optional[dict[str, Any]]], *, require_complete: bool) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    written = 0
    with tmp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            if row is None:
                if require_complete:
                    raise RuntimeError(f"Cannot finalize {path}: missing rows.")
                continue
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    tmp_path.replace(path)
    return written


def progress_path(out_path: Path) -> Path:
    return out_path.with_name(f"{out_path.name}.progress.jsonl")


def load_progress(out_path: Path, *, total: int) -> Tuple[list[Optional[dict[str, Any]]], int]:
    path = progress_path(out_path)
    out_rows: list[Optional[dict[str, Any]]] = [None] * total
    if not path.exists():
        return out_rows, 0

    restored = 0
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            idx = entry.get("idx")
            row = entry.get("row")
            if isinstance(idx, int) and 0 <= idx < total and isinstance(row, dict):
                if out_rows[idx] is None:
                    restored += 1
                out_rows[idx] = row
    return out_rows, restored


def append_progress(handle: Any, *, idx: int, row: dict[str, Any]) -> None:
    handle.write(
        json.dumps({"idx": idx, "timestamp": time.time(), "row": row}, ensure_ascii=False) + "\n"
    )
    handle.flush()


def fresh_output_or_resume(out_path: Path, *, total: int, overwrite: bool) -> tuple[list[Optional[dict[str, Any]]], list[int]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prog_path = progress_path(out_path)
    if overwrite and prog_path.exists():
        prog_path.unlink()
    if out_path.exists() and not overwrite and not prog_path.exists():
        raise FileExistsError(f"Output exists: {out_path}. Pass --overwrite to replace it.")

    out_rows, restored = load_progress(out_path, total=total)
    if restored:
        print(f"Resuming {out_path.name}: restored {restored}/{total} rows from {prog_path.name}")
    remaining = [idx for idx, row in enumerate(out_rows) if row is None]
    return out_rows, remaining


def finish_output(out_path: Path, out_rows: Sequence[Optional[dict[str, Any]]]) -> int:
    written = write_jsonl(out_path, out_rows, require_complete=True)
    prog_path = progress_path(out_path)
    if prog_path.exists():
        prog_path.unlink()
    return written


def new_progress_bar(*, total: int, desc: str) -> Any:
    try:
        return tqdm(total=total, desc=desc, unit="row", leave=False)
    except TypeError:
        return _NoOpProgress()
