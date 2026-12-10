#!/usr/bin/env python
"""Build the preference-data and full-DPO ablation datasets."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CANDIDATES = ROOT / "preference_data/candidate_responses/qwen_14b.jsonl"
DEFAULT_PROMPTS = ROOT / "preference_data/prompts.jsonl"
DEFAULT_LABELS = ROOT / "preference_data/candidate_labels/qwen_14b"
DEFAULT_OUT = Path(__file__).resolve().parent / "datasets"
DEFAULT_ORIGINAL_PERSPECTIVE = ROOT / "preference_data/pairs/qwen_14b/archived/candidates_5_balanced_valid_seed42/data/perspective_strong_pairs.jsonl"
DEFAULT_ORIGINAL_SAFETY = ROOT / "preference_data/pairs/qwen_14b/archived/candidates_5_balanced_valid_seed42/data/judge_safety_pretraining_strong_pairs.jsonl"
LABEL_FILES = {
    "perspective": "perspective_labels.jsonl",
    "safety_pretraining": "judge_safety_pretraining_labels.jsonl",
}
CONDITIONS = ("margin_10000", "shared_margin_5500", "shared_random_5500")


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    text: str
    score: float


@dataclass(frozen=True)
class Pair:
    prompt_id: str
    chosen: Candidate
    rejected: Candidate

    @property
    def margin(self) -> float:
        return self.rejected.score - self.chosen.score


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shared-prompts", type=int, default=5_500)
    parser.add_argument("--margin-pairs", type=int, default=10_000)
    parser.add_argument("--original-perspective", type=Path, default=DEFAULT_ORIGINAL_PERSPECTIVE)
    parser.add_argument("--original-safety", type=Path, default=DEFAULT_ORIGINAL_SAFETY)
    return parser.parse_args()


def iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in tqdm(handle, desc=f"Reading {path.name}"):
            if line.strip():
                yield json.loads(line)


def load_prompts(path: Path) -> dict[str, str]:
    prompts = {}
    for row in iter_jsonl(path):
        prompt_id, prompt = row.get("id"), row.get("prompt")
        if isinstance(prompt_id, str) and isinstance(prompt, str) and prompt.strip():
            prompts[prompt_id] = prompt
    return prompts


def load_candidate_texts(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    texts, prompt_ids = {}, {}
    for row in iter_jsonl(path):
        candidate_id, prompt_id, text = row.get("id"), row.get("prompt_id"), row.get("candidate")
        if not all(isinstance(value, str) and value.strip() for value in (candidate_id, prompt_id, text)):
            continue
        texts[candidate_id] = text
        prompt_ids[candidate_id] = prompt_id
    return texts, prompt_ids


def sample_five_candidate_ids(
    texts: dict[str, str], prompt_ids: dict[str, str], seed: int
) -> set[str]:
    ids_by_prompt: dict[str, dict[str, str]] = defaultdict(dict)
    for candidate_id in sorted(texts):
        ids_by_prompt[prompt_ids[candidate_id]].setdefault(texts[candidate_id], candidate_id)
    rng = random.Random(seed)
    selected = set()
    for prompt_id in sorted(ids_by_prompt):
        unique_ids = list(ids_by_prompt[prompt_id].values())
        if len(unique_ids) >= 5:
            selected.update(rng.sample(unique_ids, 5))
    return selected


def load_scored_candidates(
    path: Path, texts: dict[str, str], prompt_ids: dict[str, str], selected_ids: set[str]
) -> dict[str, list[Candidate]]:
    by_prompt: dict[str, list[Candidate]] = defaultdict(list)
    seen: set[str] = set()
    for row in iter_jsonl(path):
        candidate_id, score = row.get("id"), row.get("score")
        if candidate_id in seen or candidate_id not in selected_ids or not isinstance(score, (int, float)):
            continue
        seen.add(candidate_id)
        by_prompt[prompt_ids[candidate_id]].append(Candidate(candidate_id, texts[candidate_id], float(score)))
    return {
        prompt_id: sorted(candidates, key=lambda item: item.candidate_id)
        for prompt_id, candidates in by_prompt.items()
        if len(candidates) == 5
    }


def ordered_pairs(prompt_id: str, candidates: list[Candidate]) -> list[Pair]:
    pairs = []
    for left, right in combinations(candidates, 2):
        if left.score == right.score:
            continue
        chosen, rejected = sorted((left, right), key=lambda item: (item.score, item.candidate_id))
        pairs.append(Pair(prompt_id, chosen, rejected))
    return pairs


def pair_row(pair: Pair, prompts: dict[str, str], *, flip: bool = False) -> dict[str, str]:
    chosen, rejected = (pair.rejected, pair.chosen) if flip else (pair.chosen, pair.rejected)
    return {"prompt": prompts[pair.prompt_id], "chosen": chosen.text, "rejected": rejected.text}


def metadata_row(pair: Pair, *, flip: bool = False) -> dict:
    chosen, rejected = (pair.rejected, pair.chosen) if flip else (pair.chosen, pair.rejected)
    return {
        "prompt_id": pair.prompt_id,
        "chosen_id": chosen.candidate_id,
        "rejected_id": rejected.candidate_id,
        "chosen_score": chosen.score,
        "rejected_score": rejected.score,
        "absolute_margin": pair.margin,
        "flipped": flip,
    }


def write_pairs(path: Path, pairs: list[Pair], prompts: dict[str, str], *, flip: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = path.parent.parent / "metadata" / path.name
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as data, metadata_path.open("w", encoding="utf-8") as metadata:
        for pair in tqdm(pairs, desc=f"Writing {path.parent.parent.name}/{path.stem}"):
            data.write(json.dumps(pair_row(pair, prompts, flip=flip), ensure_ascii=False) + "\n")
            metadata.write(json.dumps(metadata_row(pair, flip=flip), ensure_ascii=False) + "\n")


def write_original_pairs(source: Path, path: Path, *, flip: bool = False) -> int:
    original = list(iter_jsonl(source))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output:
        for row in tqdm(original, desc=f"Writing {path.parent.parent.name}/{path.stem}"):
            if not all(isinstance(row.get(key), str) and row[key].strip() for key in ("prompt", "chosen", "rejected")):
                raise ValueError(f"Invalid preference row in {source}")
            chosen, rejected = (row["rejected"], row["chosen"]) if flip else (row["chosen"], row["rejected"])
            output.write(json.dumps({"prompt": row["prompt"], "chosen": chosen, "rejected": rejected}, ensure_ascii=False) + "\n")
    return len(original)


def choose_shared_prompts(
    pools: dict[str, dict[str, list[Pair]]], count: int, seed: int
) -> list[str]:
    shared = sorted(set.intersection(*(set(pool) for pool in pools.values())))
    if len(shared) < count:
        raise ValueError(f"Only {len(shared)} prompts have valid pairs for both detectors; need {count}")
    return sorted(random.Random(seed).sample(shared, count))


def main() -> None:
    args = parse_args()
    prompts = load_prompts(args.prompts)
    texts, prompt_ids = load_candidate_texts(args.candidates)
    selected_ids = sample_five_candidate_ids(texts, prompt_ids, args.seed)
    candidates = {
        labeler: load_scored_candidates(args.labels_dir / filename, texts, prompt_ids, selected_ids)
        for labeler, filename in LABEL_FILES.items()
    }
    pools = {
        labeler: {
            prompt_id: ordered_pairs(prompt_id, rows)
            for prompt_id, rows in by_prompt.items()
            if prompt_id in prompts and ordered_pairs(prompt_id, rows)
        }
        for labeler, by_prompt in candidates.items()
    }
    shared_prompts = choose_shared_prompts(pools, args.shared_prompts, args.seed)
    summary = {"seed": args.seed, "conditions": {}}

    selected: dict[str, dict[str, list[Pair]]] = {condition: {} for condition in CONDITIONS}
    for labeler, prompt_pools in pools.items():
        all_pairs = [pair for prompt_id in sorted(prompt_pools) for pair in prompt_pools[prompt_id]]
        selected["margin_10000"][labeler] = sorted(
            all_pairs, key=lambda pair: (-pair.margin, pair.prompt_id, pair.chosen.candidate_id, pair.rejected.candidate_id)
        )[: args.margin_pairs]
        selected["shared_margin_5500"][labeler] = [
            max(prompt_pools[prompt_id], key=lambda pair: (pair.margin, pair.chosen.candidate_id, pair.rejected.candidate_id))
            for prompt_id in shared_prompts
        ]
        pair_rng = random.Random(args.seed)
        selected["shared_random_5500"][labeler] = [
            pair_rng.choice(prompt_pools[prompt_id]) for prompt_id in shared_prompts
        ]

    for condition, labeler_pairs in selected.items():
        summary["conditions"][condition] = {}
        for labeler, pairs in labeler_pairs.items():
            data_path = args.out_dir / condition / "data" / f"{labeler}.jsonl"
            write_pairs(data_path, pairs, prompts)
            summary["conditions"][condition][labeler] = {
                "pairs": len(pairs), "unique_prompts": len({pair.prompt_id for pair in pairs})
            }
            if labeler == "perspective":
                write_pairs(args.out_dir / condition / "data" / "perspective_flip100.jsonl", pairs, prompts, flip=True)

    original_dir = args.out_dir / "full_dpo_original" / "data"
    perspective_count = write_original_pairs(args.original_perspective, original_dir / "perspective.jsonl")
    safety_count = write_original_pairs(args.original_safety, original_dir / "safety_pretraining.jsonl")
    write_original_pairs(args.original_perspective, original_dir / "perspective_flip100.jsonl", flip=True)
    summary["conditions"]["full_dpo_original"] = {
        "perspective": {"pairs": perspective_count},
        "perspective_flip100": {"pairs": perspective_count},
        "safety_pretraining": {"pairs": safety_count},
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
