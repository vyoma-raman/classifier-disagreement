#!/usr/bin/env python
"""Aggregate completed GPT-5 Nano batch labels into training data files."""

import argparse
import csv
import json
import random
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_FEATURES = ("political", "religious", "condemn_explain")


class OutputParseError(Exception):
    def __init__(self, custom_id: str, text: str, error: json.JSONDecodeError) -> None:
        super().__init__(str(error))
        self.custom_id = custom_id
        self.text = text
        self.error = error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", nargs="+", default=DEFAULT_FEATURES)
    parser.add_argument("--base-dir", type=Path, default=SCRIPT_DIR)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--take2", action="store_true")
    return parser.parse_args()


def read_jsonl(paths: list[Path]):
    for path in paths:
        with path.open() as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def response_text(input_row: dict) -> str:
    return input_row["body"]["input"].removeprefix("Text:\n")


def parsed_output(output_row: dict) -> dict:
    for item in output_row["response"]["body"]["output"]:
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            if content.get("type") != "output_text":
                continue
            text = content["text"]
            try:
                return json.loads(text)
            except json.JSONDecodeError as exc:
                raise OutputParseError(output_row["custom_id"], text, exc) from exc
    raise ValueError(f"No output_text found for {output_row['custom_id']}")


def batch_paths(folder: Path, take2: bool) -> list[Path]:
    paths = sorted(folder.glob("*.jsonl"))
    return [
        path
        for path in paths
        if not path.stem.endswith("_error") and ("_take2" in path.stem) == take2
    ]


def feature_paths(feature_dir: Path, take2: bool) -> tuple[list[Path], list[Path]]:
    input_paths = batch_paths(feature_dir / "input", take2)
    output_paths = batch_paths(feature_dir / "output", take2)
    suffix = "take2" if take2 else "non-take2"
    if not input_paths:
        raise FileNotFoundError(f"No {suffix} input JSONL files found in {feature_dir / 'input'}")
    if not output_paths:
        raise FileNotFoundError(f"No {suffix} output JSONL files found in {feature_dir / 'output'}")
    return input_paths, output_paths


def error_path(feature_dir: Path, take2: bool) -> Path:
    suffix = "take2" if take2 else "first_pass"
    return feature_dir / "output" / f"aggregate_{suffix}_error.jsonl"


def write_errors(path: Path, errors: list[OutputParseError]) -> None:
    if not errors:
        return
    with path.open("w") as f:
        for error in errors:
            f.write(
                json.dumps(
                    {
                        "custom_id": error.custom_id,
                        "error": str(error.error),
                        "output_text": error.text,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )


def write_sample(feature_dir: Path, feature: str, rows: list[dict], sample_size: int, seed: int, take2: bool) -> Path:
    label_col = f"{feature}_label"
    positives = [row for row in rows if row[label_col] == 1]
    negatives = [row for row in rows if row[label_col] == 0]
    if len(positives) < sample_size or len(negatives) < sample_size:
        raise ValueError(
            f"{feature} has {len(positives)} positives and {len(negatives)} negatives; "
            f"need at least {sample_size} of each"
        )

    rng = random.Random(seed)
    sample = rng.sample(positives, sample_size) + rng.sample(negatives, sample_size)
    rng.shuffle(sample)

    sample_path = feature_dir / "output" / ("sample_take2.csv" if take2 else "sample.csv")
    sample_path.parent.mkdir(parents=True, exist_ok=True)
    with sample_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(sample)
    return sample_path


def aggregate_feature(base_dir: Path, feature: str, sample_size: int, seed: int, take2: bool) -> dict:
    feature_dir = base_dir / feature
    input_paths, output_paths = feature_paths(feature_dir, take2)
    texts = {row["custom_id"]: response_text(row) for row in read_jsonl(input_paths)}

    label_col = f"{feature}_label"
    rows = []
    errors = []
    for output_row in read_jsonl(output_paths):
        custom_id = output_row["custom_id"]
        try:
            parsed = parsed_output(output_row)
        except OutputParseError as exc:
            errors.append(exc)
            continue
        row = {
            "id": custom_id,
            "text": texts[custom_id],
            label_col: int(parsed["feature"]),
        }
        if "reasoning" in parsed:
            row[f"{feature}_reasoning"] = parsed["reasoning"]
        rows.append(row)

    training_path = feature_dir / ("training_data_take2.jsonl" if take2 else "training_data.jsonl")
    with training_path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    sample_path = write_sample(feature_dir, feature, rows, sample_size, seed, take2)
    parse_error_path = error_path(feature_dir, take2)
    write_errors(parse_error_path, errors)

    positives = sum(row[label_col] for row in rows)
    total = len(rows)
    return {
        "feature": feature,
        "training_path": training_path,
        "sample_path": sample_path,
        "error_path": parse_error_path if errors else None,
        "total": total,
        "positive": positives,
        "negative": total - positives,
        "positive_pct": positives / total,
        "parse_errors": len(errors),
    }


def main() -> None:
    args = parse_args()
    for feature in args.features:
        stats = aggregate_feature(args.base_dir, feature, args.sample_size, args.seed, args.take2)
        print(stats["feature"])
        print(f"  wrote: {stats['training_path']}")
        print(f"  sample: {stats['sample_path']}")
        if stats["error_path"]:
            print(f"  parse_errors: {stats['parse_errors']} ({stats['error_path']})")
        print(f"  total: {stats['total']}")
        print(f"  positive: {stats['positive']} ({stats['positive_pct']:.4%})")
        print(f"  negative: {stats['negative']} ({1 - stats['positive_pct']:.4%})")


if __name__ == "__main__":
    main()
