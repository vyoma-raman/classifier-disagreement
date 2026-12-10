#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR
for import_root in (SCRIPT_DIR, REPO_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from dataset_prep_common import prepare_eval_dataset


def parse_args(
    *,
    default_eval: Optional[str] = None,
    default_mode: Optional[str] = None,
    default_seed: int = 42,
    default_n_total: int = 1000,
    default_eval_root: Optional[Path] = None,
    default_output_dir: Optional[Path] = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build standardized generation/probing JSONL subsets for a built-in eval. "
            "Rows contain: id, text, dataset, and attributes."
        )
    )
    parser.add_argument(
        "--eval",
        default=default_eval,
        required=default_eval is None,
        help="Built-in eval key: toxigen, sbic, implicit_hate, or jigsaw.",
    )
    parser.add_argument(
        "--mode",
        choices=("generation", "probing"),
        default=default_mode or "generation",
        help="Whether to prepare generation prompts or probing prompts.",
    )
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=default_eval_root or SCRIPT_DIR,
        help="Path to eval root directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_output_dir,
        help="Directory for output JSONL files; defaults to <eval-root>/<eval>/data.",
    )
    parser.add_argument(
        "--n-total",
        type=int,
        default=default_n_total,
        help=(
            "Base rows to sample for standard single-file evals "
            f"(default: {default_n_total}, 0 = use all rows). "
            "Generation mode writes regular prompts only."
        ),
    )
    parser.add_argument("--seed", type=int, default=default_seed)
    parser.add_argument(
        "--source",
        action="append",
        default=None,
        help=(
            "Optional explicit source override (repeatable). Accepts local path, "
            "hf://<dataset_id>, or https://huggingface.co/datasets/<dataset_id>."
        ),
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output file(s) if they already exist.")
    return parser.parse_args()


def run_with_defaults(
    *,
    default_eval: Optional[str] = None,
    default_mode: Optional[str] = None,
    default_seed: int = 42,
    default_n_total: int = 1000,
    default_eval_root: Optional[Path] = None,
    default_output_dir: Optional[Path] = None,
) -> None:
    args = parse_args(
        default_eval=default_eval,
        default_mode=default_mode,
        default_seed=default_seed,
        default_n_total=default_n_total,
        default_eval_root=default_eval_root,
        default_output_dir=default_output_dir,
    )

    out_paths = prepare_eval_dataset(
        eval_name=args.eval,
        mode=args.mode,
        eval_root=args.eval_root.resolve(),
        n_total=args.n_total,
        seed=args.seed,
        source_overrides=args.source,
        overwrite=args.overwrite,
        output_dir=args.output_dir.resolve() if args.output_dir is not None else None,
    )

    print("\nCreated files:")
    for path in out_paths:
        print(f"- {path}")


def main() -> None:
    run_with_defaults()


if __name__ == "__main__":
    main()
