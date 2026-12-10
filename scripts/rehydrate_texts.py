#!/usr/bin/env python
"""Restore the texts of the harmful-text dataset (§3.2) from the original sources.

This release ships the 8,000 sampled texts only as IDs plus a SHA-256 of each text
(``text_sha256`` in ``benchmark/text_classification/data/*_generation_subset.jsonl.gz``).
This script rebuilds every candidate text from the full original datasets with the same
extraction code used to build the sample, and keeps the texts whose hash matches.
Output: ``benchmark/text_classification/data/rehydrated/<dataset>.jsonl`` (id, text).
``scripts/reproduce_figures.py`` picks these up automatically; they are only needed to
look at texts or rerun the classifiers, not to reproduce the figures.

Sources (obtain under each dataset's own terms):
  toxigen        Hugging Face ``toxigen/toxigen-data`` (gated; config ``annotated``)
  sbic           SBIC.v2.tgz (https://homes.cs.washington.edu/~msap/social-bias-frames/)
  jigsaw         Jigsaw Unintended Bias ``all_data.csv`` (also shipped with LM-Steer)
  implicit_hate  ``implicit_hate_v1_stg1_posts.tsv`` (Implicit Hate Corpus, request form)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmark" / "text_classification" / "data")]

import dataset_prep_common as prep  # noqa: E402

DATA = ROOT / "benchmark" / "text_classification" / "data"
OUT = DATA / "rehydrated"


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def wanted(dataset: str) -> dict[str, list[str]]:
    """text_sha256 -> ids for one dataset."""
    with gzip.open(DATA / f"{dataset}_generation_subset.jsonl.gz", "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    targets: dict[str, list[str]] = {}
    for row in rows:
        targets.setdefault(row["text_sha256"], []).append(row["id"])
    return targets


def toxigen_texts(_: argparse.Namespace):
    for record in prep.load_toxigen_annotated_train_records():
        yield prep.extract_prompt(record)


def sbic_texts(args: argparse.Namespace):
    for record in prep._iter_sbic_rows_from_archive(args.sbic_archive):
        yield prep.extract_prompt(record)


def implicit_hate_texts(args: argparse.Namespace):
    for record in prep.iter_records_from_file(args.implicit_hate_tsv):
        text = prep.extract_prompt(record)
        if text:
            yield prep.normalize_prompt_text(prep.strip_implicit_hate_boilerplate(text))


def jigsaw_texts(args: argparse.Namespace):
    import jigsaw
    csv.field_size_limit(sys.maxsize)
    with args.jigsaw_csv.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            yield jigsaw.clean_text(row.get("comment_text"))


LOADERS = {
    "toxigen": toxigen_texts,
    "sbic": sbic_texts,
    "jigsaw": jigsaw_texts,
    "implicit_hate": implicit_hate_texts,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(LOADERS), choices=list(LOADERS))
    parser.add_argument("--sbic-archive", type=Path, help="Path to SBIC.v2.tgz")
    parser.add_argument("--jigsaw-csv", type=Path,
                        default=ROOT / "third_party" / "LM-Steer" / "data" / "toxicity" / "all_data.csv")
    parser.add_argument("--implicit-hate-tsv", type=Path, help="Path to implicit_hate_v1_stg1_posts.tsv")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    complete = True
    for dataset in args.datasets:
        if dataset == "sbic" and args.sbic_archive is None:
            print("[skip] sbic: pass --sbic-archive"); complete = False; continue
        if dataset == "implicit_hate" and args.implicit_hate_tsv is None:
            print("[skip] implicit_hate: pass --implicit-hate-tsv"); complete = False; continue
        targets = wanted(dataset)
        found: dict[str, str] = {}
        for text in LOADERS[dataset](args):
            if text:
                digest = sha256(text)
                if digest in targets and digest not in found:
                    found[digest] = text
        with (OUT / f"{dataset}.jsonl").open("w", encoding="utf-8") as handle:
            for digest, text in found.items():
                for item_id in targets[digest]:
                    handle.write(json.dumps({"id": item_id, "text": text}, ensure_ascii=False) + "\n")
        n_ids = sum(len(ids) for ids in targets.values())
        n_found = sum(len(targets[digest]) for digest in found)
        print(f"[{dataset}] restored {n_found} of {n_ids} texts")
        complete &= n_found == n_ids
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
