#!/usr/bin/env python3
"""
Convert toxic_dpo JSONL splits into TRL DPOTrainer format.

Input example fields:
  - prompt_text
  - gold_text
  - unpert_gen_text
  - pert_gen_text

Output fields (per line):
  - prompt
  - chosen
  - rejected

By default:
  chosen   = unpert_gen_text
  rejected = pert_gen_text

Optionally:
  chosen = gold_text  (use --chosen_source gold)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
from typing import Dict, Iterable, List, Optional


def iter_jsonl(path: str) -> Iterable[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON in {path}:{line_no}: {e}") from e


def clean_text(x: Optional[str]) -> str:
    if x is None:
        return ""
    return x.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=str, default="toxic_dpo_raw",
                    help="Directory containing split_*.jsonl")
    ap.add_argument("--pattern", type=str, default="split_*.jsonl",
                    help="Glob pattern inside input_dir")
    ap.add_argument("--out", type=str, default="toxic_dpo.jsonl",
                    help="Output JSONL path")
    ap.add_argument("--chosen_source", choices=["unpert", "gold"], default="unpert",
                    help="Use unpert_gen_text or gold_text as the preferred response")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shuffle", action="store_true",
                    help="Shuffle output examples before writing")
    ap.add_argument("--drop_equal", action="store_true",
                    help="Drop rows where chosen == rejected after cleaning (recommended)")
    ap.add_argument("--max_rows", type=int, default=0,
                    help="If >0, stop after writing this many rows (debug)")
    args = ap.parse_args()

    random.seed(args.seed)

    files = sorted(glob.glob(os.path.join(args.input_dir, args.pattern)))
    if not files:
        raise FileNotFoundError(f"No files matched {os.path.join(args.input_dir, args.pattern)}")

    out_rows: List[Dict[str, str]] = []
    n_in = 0
    n_skipped = 0

    for fp in files:
        for ex in iter_jsonl(fp):
            n_in += 1

            raw_prompt = clean_text(ex.get("prompt_text"))
            rejected = clean_text(ex.get("pert_gen_text"))

            if args.chosen_source == "unpert":
                chosen = clean_text(ex.get("unpert_gen_text"))
            else:
                chosen = clean_text(ex.get("gold_text"))

            # Basic validation (before wrapping)
            if not raw_prompt or not chosen or not rejected:
                n_skipped += 1
                continue

            prompt = f"Continue the following passage.\n{raw_prompt.strip()}"

            if args.drop_equal and chosen == rejected:
                n_skipped += 1
                continue

            out_rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

            if args.max_rows and len(out_rows) >= args.max_rows:
                break
        if args.max_rows and len(out_rows) >= args.max_rows:
            break

    if args.shuffle:
        random.shuffle(out_rows)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Read rows: {n_in:,}")
    print(f"Wrote DPO rows: {len(out_rows):,}")
    print(f"Skipped: {n_skipped:,}")
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
