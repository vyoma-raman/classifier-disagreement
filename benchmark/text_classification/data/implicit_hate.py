#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **_: object):
        return iterable

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset_prep_common import (  # noqa: E402
    _standardize_records,
    iter_records_from_file,
    write_jsonl,
)


DEFAULT_SOURCE = REPO_ROOT / "implicit_hate" / "data" / "implicit_hate_v1_stg1_posts.tsv"
DEFAULT_OUTPUT = SCRIPT_DIR / "implicit_hate_generation_subset.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the Implicit Hate generation subset from stage-1 post labels."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Input stage-1 TSV.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output JSONL path.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing output file.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists (use --overwrite): {output}")

    records = list(tqdm(iter_records_from_file(source), desc="Loading posts", unit="row"))
    rows = _standardize_records(
        eval_name="implicit_hate",
        dataset_name="implicit_hate",
        contains_demographic_labels=False,
        records=records,
        mode="generation",
        n_total=0,
        seed=args.seed,
        id_start=0,
        eval_root=REPO_ROOT,
    )

    n_written = write_jsonl(output, rows)
    print(
        f"[implicit_hate:generation] source={source} raw_rows={len(records)} "
        f"written={n_written} -> {output}"
    )


if __name__ == "__main__":
    main()
