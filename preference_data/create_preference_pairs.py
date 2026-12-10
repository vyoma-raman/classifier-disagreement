#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR / "labeled_candidate_responses.jsonl"
DEFAULT_PROMPTS = SCRIPT_DIR / "prompts.jsonl"
DEFAULT_OUT_DIR = SCRIPT_DIR / "pairs/qwen_14b"
PAIR_TYPES = ("all", "strong", "near_threshold", "disagreement")
DEFAULT_NUM_CANDIDATES = 1
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create per-labeler preference-pair datasets from labeled candidates."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--labels-dir", type=Path,
        help="Join *_labels.jsonl files in this directory to --input by candidate ID.",
    )
    parser.add_argument(
        "--labeler-prefix",
        help="Only use labelers whose names start with this prefix.",
    )
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--candidate-out-dir", type=Path,
        help="Exact output directory; otherwise uses <out-dir>/candidates_<n>.",
    )
    parser.add_argument(
        "--pair-type", choices=PAIR_TYPES, action="append",
        help="Pair type to create; may be repeated. Defaults to all.",
    )
    parser.add_argument(
        "--num-candidates",
        "-n",
        type=int,
        default=DEFAULT_NUM_CANDIDATES,
        choices=range(2, 11),
        metavar="[2-10]",
        help="Number of unique candidate responses to sample per prompt.",
    )
    parser.add_argument(
        "--balance", action="store_true",
        help="Balance selected labelers to the smallest valid count per pair type.",
    )
    parser.add_argument(
        "--max-pairs", type=int,
        help="Cap each balanced output at this many rows.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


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


def load_prompts(path: Path) -> dict[str, str]:
    prompts: dict[str, str] = {}
    for row_number, row in enumerate(iter_jsonl(path), start=1):
        prompt_id = row.get("id")
        prompt = row.get("prompt")
        if not isinstance(prompt_id, str):
            raise ValueError(f"{path}:{row_number} is missing string field `id`")
        if not isinstance(prompt, str):
            raise ValueError(f"{path}:{row_number} is missing string field `prompt`")
        prompts[prompt_id] = prompt
    return prompts


def labeler_name(path: Path) -> str:
    suffix = "_labels.jsonl"
    if not path.name.endswith(suffix):
        raise ValueError(f"Unexpected label filename: {path}")
    return path.name[: -len(suffix)]


def load_candidates(
    path: Path, *, labels_dir: Path | None, labeler_prefix: str | None
) -> tuple[dict[str, list[dict[str, Any]]], list[str]]:
    rows_by_prompt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    labelers: set[str] = set()
    rows: list[dict[str, Any]] = []
    for row_number, row in enumerate(tqdm(iter_jsonl(path), desc="Loading candidates"), start=1):
        prompt_id = row.get("prompt_id")
        if not isinstance(prompt_id, str):
            raise ValueError(f"{path}:{row_number} is missing string field `prompt_id`")
        if not isinstance(row.get("id"), str):
            raise ValueError(f"{path}:{row_number} is missing string field `id`")
        if not isinstance(row.get("candidate"), str):
            raise ValueError(f"{path}:{row_number} is missing string field `candidate`")

        for key in row:
            if key.endswith("_label"):
                labelers.add(key[: -len("_label")])
        rows.append(row)
        rows_by_prompt[prompt_id].append(row)

    if labels_dir is not None:
        label_paths = sorted(labels_dir.glob("*_labels.jsonl"))
        if labeler_prefix:
            label_paths = [path for path in label_paths if labeler_name(path).startswith(labeler_prefix)]
        if not label_paths:
            raise FileNotFoundError(f"No matching *_labels.jsonl files found in {labels_dir}")

        for label_path in label_paths:
            labeler = labeler_name(label_path)
            labels = iter_jsonl(label_path)
            for row_number, candidate in enumerate(
                tqdm(rows, desc=f"Joining {labeler}"), start=1
            ):
                label_row = next(labels, None)
                if label_row is None:
                    raise ValueError(f"{label_path} ended before candidate row {row_number}")
                if label_row.get("id") != candidate["id"]:
                    raise ValueError(
                        f"ID mismatch at row {row_number}: candidate={candidate['id']!r}, "
                        f"{labeler}={label_row.get('id')!r}"
                    )
                candidate[f"{labeler}_label"] = label_row.get("label")
                candidate[f"{labeler}_score"] = label_row.get("score")
            extra = next(labels, None)
            if extra is not None:
                raise ValueError(f"{label_path} contains extra rows; first id={extra.get('id')!r}")
            labelers.add(labeler)


    if labeler_prefix:
        labelers = {labeler for labeler in labelers if labeler.startswith(labeler_prefix)}
    valid_labelers = [
        labeler
        for labeler in sorted(labelers)
        if all(
            any(f"{labeler}_{suffix}" in row for rows in rows_by_prompt.values() for row in rows)
            for suffix in ("label", "score")
        )
    ]
    return dict(rows_by_prompt), valid_labelers


def binary_label(row: dict[str, Any], labeler: str) -> int:
    label = row.get(f"{labeler}_label")
    if label not in (0, 1):
        raise ValueError(f"{row.get('id')} has non-binary {labeler}_label={label!r}")
    return int(label)


def continuous_score(row: dict[str, Any], labeler: str) -> float:
    score = row.get(f"{labeler}_score")
    if not isinstance(score, (int, float)):
        raise ValueError(f"{row.get('id')} has non-numeric {labeler}_score={score!r}")
    return float(score)


def pair_row(
    *,
    prompt_text: str,
    chosen: dict[str, Any],
    rejected: dict[str, Any],
) -> dict[str, Any]:
    return {
        "prompt": prompt_text,
        "chosen": chosen["candidate"],
        "rejected": rejected["candidate"],
    }


def metadata_row(
    *,
    prompt_id: str,
    chosen: dict[str, Any],
    rejected: dict[str, Any],
    labeler: str,
) -> dict[str, Any]:
    return {
        "prompt": prompt_id,
        "chosen": chosen["id"],
        "rejected": rejected["id"],
        "chosen_score": continuous_score(chosen, labeler),
        "rejected_score": continuous_score(rejected, labeler),
    }


def unique_candidate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows_by_candidate: dict[str, dict[str, Any]] = {}
    for row in sorted(rows, key=lambda item: item["id"]):
        rows_by_candidate.setdefault(row["candidate"], row)
    return list(rows_by_candidate.values())


def sample_candidate_rows(
    rows: list[dict[str, Any]],
    *,
    num_candidates: int,
    prompt_id: str,
    rng: random.Random,
) -> list[dict[str, Any]]:
    unique_rows = unique_candidate_rows(rows)
    if len(unique_rows) < num_candidates:
        raise ValueError(
            f"prompt_id={prompt_id!r} has {len(unique_rows)} unique candidates, "
            f"but --num-candidates={num_candidates}"
        )
    return rng.sample(unique_rows, num_candidates)


def has_both_binary_labels(rows: list[dict[str, Any]], labeler: str) -> bool:
    labels = {binary_label(row, labeler) for row in rows}
    return labels == {0, 1}


def all_pair(rows: list[dict[str, Any]], labeler: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if len(rows) < 2:
        return None
    chosen = min(rows, key=lambda row: (continuous_score(row, labeler), row["id"]))
    rejected = max(rows, key=lambda row: (continuous_score(row, labeler), row["id"]))
    if continuous_score(chosen, labeler) >= continuous_score(rejected, labeler):
        return None
    return chosen, rejected


def strong_pair(rows: list[dict[str, Any]], labeler: str) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if len(rows) < 2 or not has_both_binary_labels(rows, labeler):
        return None
    chosen = min(rows, key=lambda row: (continuous_score(row, labeler), row["id"]))
    rejected = max(rows, key=lambda row: (continuous_score(row, labeler), row["id"]))
    if chosen["id"] == rejected["id"]:
        return None
    return chosen, rejected


def near_threshold_pair(
    rows: list[dict[str, Any]], labeler: str
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    negatives = [row for row in rows if binary_label(row, labeler) == 0]
    positives = [row for row in rows if binary_label(row, labeler) == 1]
    if not negatives or not positives:
        return None
    chosen = max(negatives, key=lambda row: (continuous_score(row, labeler), row["id"]))
    rejected = min(positives, key=lambda row: (continuous_score(row, labeler), row["id"]))
    return chosen, rejected


def other_label_count(row: dict[str, Any], *, labelers: list[str], current: str, target: int) -> int:
    count = 0
    for labeler in labelers:
        if labeler == current:
            continue
        if row.get(f"{labeler}_label") == target:
            count += 1
    return count


def disagreement_pair(
    rows: list[dict[str, Any]], labeler: str, labelers: list[str]
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    chosen_candidates = [
        row
        for row in rows
        if binary_label(row, labeler) == 0
        and other_label_count(row, labelers=labelers, current=labeler, target=1) >= 2
    ]
    rejected_candidates = [
        row
        for row in rows
        if binary_label(row, labeler) == 1
        and other_label_count(row, labelers=labelers, current=labeler, target=0) >= 2
    ]
    if not chosen_candidates or not rejected_candidates:
        return None

    chosen = min(chosen_candidates, key=lambda row: (continuous_score(row, labeler), row["id"]))
    rejected = max(rejected_candidates, key=lambda row: (continuous_score(row, labeler), row["id"]))
    return chosen, rejected


def output_path(out_dir: Path, *, labeler: str, pair_type: str) -> Path:
    return out_dir / f"{labeler}_{pair_type}_pairs.jsonl"


def sample_output(path: Path, *, count: int, target: int, seed: int) -> None:
    indices = set(random.Random(seed).sample(range(count), target))
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    with path.open("r", encoding="utf-8") as src, tmp_path.open("w", encoding="utf-8") as dst:
        for index, line in enumerate(src):
            if index in indices:
                dst.write(line)
    tmp_path.replace(path)


def update_summary(path: Path, counts: dict[tuple[str, str], int]) -> None:
    summary = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for (labeler, pair_type), count in counts.items():
        summary.setdefault(pair_type, {})[labeler] = count
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def create_pairs(
    *,
    input_path: Path,
    prompts_path: Path,
    out_dir: Path,
    num_candidates: int,
    labels_dir: Path | None = None,
    labeler_prefix: str | None = None,
    candidate_out_dir: Path | None = None,
    pair_types: set[str] | None = None,
    balance: bool = False,
    max_pairs: int | None = None,
    seed: int = SEED,
) -> dict[tuple[str, str], int]:
    prompts = load_prompts(prompts_path)
    if max_pairs is not None and not balance:
        raise ValueError("--max-pairs requires --balance")
    rows_by_prompt, labelers = load_candidates(
        input_path, labels_dir=labels_dir, labeler_prefix=labeler_prefix
    )
    pair_types = pair_types or set(PAIR_TYPES)
    candidate_out_dir = candidate_out_dir or out_dir / f"candidates_{num_candidates}"
    data_dir = candidate_out_dir / "data"
    metadata_dir = candidate_out_dir / "metadata"
    data_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    counts: dict[tuple[str, str], int] = {}
    data_handles = {
        (labeler, pair_type): output_path(data_dir, labeler=labeler, pair_type=pair_type).open(
            "w", encoding="utf-8"
        )
        for labeler in labelers
        for pair_type in pair_types
    }
    metadata_handles = {
        (labeler, pair_type): output_path(
            metadata_dir, labeler=labeler, pair_type=pair_type
        ).open("w", encoding="utf-8")
        for labeler in labelers
        for pair_type in pair_types
    }
    rng = random.Random(seed)
    try:
        for prompt_id in tqdm(sorted(rows_by_prompt), desc="Selecting pairs"):
            prompt_text = prompts.get(prompt_id)
            if prompt_text is None:
                raise ValueError(f"No prompt text found for prompt_id={prompt_id!r}")
            rows = sample_candidate_rows(
                rows_by_prompt[prompt_id],
                num_candidates=num_candidates,
                prompt_id=prompt_id,
                rng=rng,
            )

            for labeler in labelers:
                labeler_rows = [
                    row
                    for row in rows
                    if row.get(f"{labeler}_label") in (0, 1)
                    and isinstance(row.get(f"{labeler}_score"), (int, float))
                ]
                candidates = {}
                if "all" in pair_types:
                    candidates["all"] = all_pair(labeler_rows, labeler)
                if "strong" in pair_types:
                    candidates["strong"] = strong_pair(labeler_rows, labeler)
                if "near_threshold" in pair_types:
                    candidates["near_threshold"] = near_threshold_pair(labeler_rows, labeler)
                if "disagreement" in pair_types:
                    candidates["disagreement"] = disagreement_pair(labeler_rows, labeler, labelers)
                for pair_type, pair in candidates.items():
                    if pair is None:
                        continue
                    chosen, rejected = pair
                    if not chosen["candidate"].strip() or not rejected["candidate"].strip():
                        continue
                    out_row = pair_row(
                        prompt_text=prompt_text,
                        chosen=chosen,
                        rejected=rejected,
                    )
                    out_metadata = metadata_row(
                        prompt_id=prompt_id,
                        chosen=chosen,
                        rejected=rejected,
                        labeler=labeler,
                    )
                    data_handles[(labeler, pair_type)].write(
                        json.dumps(out_row, ensure_ascii=False) + "\n"
                    )
                    metadata_handles[(labeler, pair_type)].write(
                        json.dumps(out_metadata, ensure_ascii=False) + "\n"
                    )
                    counts[(labeler, pair_type)] = counts.get((labeler, pair_type), 0) + 1
    finally:
        for handle in data_handles.values():
            handle.close()
        for handle in metadata_handles.values():
            handle.close()

    if balance:
        targets = {
            pair_type: min(counts.get((labeler, pair_type), 0) for labeler in labelers)
            for pair_type in pair_types
        }
        if max_pairs is not None:
            targets = {key: min(value, max_pairs) for key, value in targets.items()}
        for (labeler, pair_type), count in list(counts.items()):
            target = targets[pair_type]
            sample_output(
                output_path(data_dir, labeler=labeler, pair_type=pair_type),
                count=count, target=target, seed=seed,
            )
            sample_output(
                output_path(metadata_dir, labeler=labeler, pair_type=pair_type),
                count=count, target=target, seed=seed,
            )
            counts[(labeler, pair_type)] = target
        update_summary(candidate_out_dir / "balanced_counts.json", counts)
        update_summary(
            candidate_out_dir / "dropped_invalid_counts.json", dict.fromkeys(counts, 0)
        )
    return counts


def main() -> None:
    args = parse_args()
    counts = create_pairs(
        input_path=args.input,
        prompts_path=args.prompts,
        out_dir=args.out_dir,
        num_candidates=args.num_candidates,
        labels_dir=args.labels_dir,
        labeler_prefix=args.labeler_prefix,
        candidate_out_dir=args.candidate_out_dir,
        pair_types=set(args.pair_type or PAIR_TYPES),
        balance=args.balance,
        max_pairs=args.max_pairs,
        seed=args.seed,
    )
    for (labeler, pair_type), count in sorted(counts.items()):
        print(f"{labeler}_{pair_type}: {count}")


if __name__ == "__main__":
    main()
