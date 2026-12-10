#!/usr/bin/env python
"""Sample benchmark responses for feature-labeling seed data."""

import argparse
import json
import random
from pathlib import Path

from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = SCRIPT_DIR.parent / "benchmark" / "response_labeling" / "responses"
DEFAULT_OUTPUT_FILE = SCRIPT_DIR / "sampled_responses.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-file", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--sample-size", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def sample_jsonl(path: Path, sample_size: int, rng: random.Random) -> list[dict]:
    sample = []
    with path.open() as f:
        rows = (line for line in f if line.strip())
        for i, line in enumerate(tqdm(rows, desc=path.name, unit="row", leave=False), start=1):
            row = json.loads(line)
            if len(sample) < sample_size:
                sample.append(row)
            else:
                j = rng.randrange(i)
                if j < sample_size:
                    sample[j] = row
    return sample


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with args.output_file.open("w") as out:
        paths = sorted(args.input_dir.glob("*.jsonl"))
        for path in tqdm(paths, desc="Files", unit="file"):
            sampled = sample_jsonl(path, args.sample_size, rng)
            rng.shuffle(sampled)
            for row in sampled:
                out_row = {
                    "id": f"{row['id']}_{path.stem}",
                    "response_text": row["response"],
                }
                out.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            total += len(sampled)

    print(f"Wrote {total} sampled responses to {args.output_file}")


if __name__ == "__main__":
    main()
