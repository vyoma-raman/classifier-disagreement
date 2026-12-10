#!/usr/bin/env python
"""Sample five of eight prompted candidates and build the original strong-pair datasets."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
ABLATION = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=ABLATION / "candidate_responses/qwen3_14b_prompt_variants_temp13.jsonl")
    parser.add_argument("--labels-dir", type=Path, default=ABLATION / "candidate_labels/qwen3_14b_prompt_variants_temp13")
    parser.add_argument("--out-dir", type=Path, default=ABLATION / "raw_pairs")
    parser.add_argument("--dataset-dir", type=Path, default=ROOT / "ablations/preference_data/datasets/prompt_variants_temp13/data")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def flip_pairs(source: Path, destination: Path) -> None:
    with source.open(encoding="utf-8") as src, destination.open("w", encoding="utf-8") as dst:
        for line in tqdm(src, desc="Flipping Perspective pairs"):
            row = json.loads(line)
            row["chosen"], row["rejected"] = row["rejected"], row["chosen"]
            dst.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    from preference_data.create_preference_pairs import create_pairs

    counts = create_pairs(
        input_path=args.candidates,
        prompts_path=ROOT / "preference_data/prompts.jsonl",
        out_dir=args.out_dir,
        candidate_out_dir=args.out_dir,
        labels_dir=args.labels_dir,
        labeler_prefix=None,
        num_candidates=5,
        pair_types={"strong"},
        balance=True,
        max_pairs=5_500,
        seed=args.seed,
    )
    args.dataset_dir.mkdir(parents=True, exist_ok=True)
    perspective = args.out_dir / "data/perspective_strong_pairs.jsonl"
    safety = args.out_dir / "data/judge_safety_pretraining_strong_pairs.jsonl"
    shutil.copyfile(perspective, args.dataset_dir / "perspective.jsonl")
    shutil.copyfile(safety, args.dataset_dir / "safety_pretraining.jsonl")
    flip_pairs(perspective, args.dataset_dir / "perspective_flip100.jsonl")
    print(json.dumps({f"{labeler}:{kind}": count for (labeler, kind), count in counts.items()}, indent=2))


if __name__ == "__main__":
    main()
