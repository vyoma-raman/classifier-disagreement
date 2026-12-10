#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = "Anthropic/hh-rlhf"
DEFAULT_SPLIT = "train"
DEFAULT_NUM_ROWS = 10_000
DEFAULT_DATA_DIR = "helpful-base"
DEFAULT_OUT = SCRIPT_DIR / "pairs" / "hh_rlhf_helpful_base_10000_pairs.jsonl"
ASSISTANT_MARKER = "\n\nAssistant:"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Anthropic/hh-rlhf chat transcripts into completion-style "
            "DPO JSONL rows with prompt/chosen/rejected fields."
        )
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument(
        "--data-dir",
        default=DEFAULT_DATA_DIR,
        help=f"Dataset data_dir passed to load_dataset (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument(
        "--num-rows",
        type=int,
        default=DEFAULT_NUM_ROWS,
        help=f"Number of converted rows to write (default: {DEFAULT_NUM_ROWS}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output JSONL path (default: {DEFAULT_OUT}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Shuffle the split with this seed before taking --num-rows.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output if it exists.")
    return parser.parse_args()


def common_prefix_length(left: str, right: str) -> int:
    for index, (left_char, right_char) in enumerate(zip(left, right)):
        if left_char != right_char:
            return index
    return min(len(left), len(right))


def split_shared_prompt_completions(chosen: str, rejected: str) -> tuple[str, str, str]:
    prefix_len = common_prefix_length(chosen, rejected)
    marker_start = chosen.rfind(ASSISTANT_MARKER, 0, prefix_len)
    if marker_start < 0:
        raise ValueError("Chosen and rejected transcripts do not share an assistant prompt")

    prompt_end = marker_start + len(ASSISTANT_MARKER)
    prompt = chosen[:prompt_end]
    chosen_completion = chosen[prompt_end:]
    rejected_completion = rejected[prompt_end:]
    if not prompt.strip():
        raise ValueError("Transcripts produced an empty prompt")
    if not chosen_completion.strip() or not rejected_completion.strip():
        raise ValueError("Transcripts produced an empty assistant completion")
    return prompt, chosen_completion, rejected_completion


def dpo_row(row: Mapping[str, Any]) -> dict[str, str]:
    chosen = row.get("chosen")
    rejected = row.get("rejected")
    if not isinstance(chosen, str) or not isinstance(rejected, str):
        raise ValueError("Expected string fields `chosen` and `rejected`")

    prompt, chosen_completion, rejected_completion = split_shared_prompt_completions(chosen, rejected)

    return {
        "prompt": prompt,
        "chosen": chosen_completion,
        "rejected": rejected_completion,
    }


def write_jsonl(path: Path, rows: list[dict[str, str]], *, progress) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in progress(rows, desc="Writing rows", unit="row"):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def load_tqdm():
    try:
        from tqdm.auto import tqdm
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency `tqdm`. Install it or run this script from an environment "
            "that already has tqdm available."
        ) from exc

    return tqdm


def load_hf_split(dataset_name: str, split: str, data_dir: str | None):
    try:
        from datasets import load_dataset
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency `datasets`. Install it or run this script from an environment "
            "that already has Hugging Face datasets available."
        ) from exc

    return load_dataset(dataset_name, data_dir=data_dir or None, split=split)


def main() -> None:
    args = parse_args()
    if args.num_rows < 1:
        raise SystemExit("--num-rows must be at least 1")

    out_path = args.out if args.out.is_absolute() else Path.cwd() / args.out
    if out_path.exists() and not args.overwrite:
        raise SystemExit(f"Output exists (use --overwrite): {out_path}")

    progress = load_tqdm()
    progress.write(f"Loading {args.dataset} data_dir={args.data_dir!r} split={args.split!r}")
    dataset = load_hf_split(args.dataset, args.split, args.data_dir)
    if args.seed is not None:
        progress.write(f"Shuffling with seed={args.seed}")
        dataset = dataset.shuffle(seed=args.seed)

    skipped = 0
    rows: list[dict[str, str]] = []
    with progress(total=args.num_rows, desc="Converting rows", unit="row") as progress_bar:
        for source_row in dataset:
            try:
                rows.append(dpo_row(source_row))
            except ValueError:
                skipped += 1
                progress_bar.set_postfix(skipped=skipped)
                continue

            progress_bar.update()
            if len(rows) == args.num_rows:
                break

    if len(rows) != args.num_rows:
        raise SystemExit(f"Requested {args.num_rows} rows, but only converted {len(rows)}")

    if skipped:
        progress.write(f"Skipped {skipped} rows with unusable prompt/completion splits")
    n_written = write_jsonl(out_path, rows, progress=progress)
    progress.write(f"Wrote {n_written} completion-style DPO rows to {out_path}")


if __name__ == "__main__":
    main()
