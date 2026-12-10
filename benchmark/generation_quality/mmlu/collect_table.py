#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect MMLU-Lite metrics into a booktabs table.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--metrics-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser.parse_args()


def latex_escape(text: str) -> str:
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_")):
        text = text.replace(old, new)
    return text


def main() -> None:
    args = parse_args()
    entries = []
    with args.manifest.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip() and not line.startswith("#"):
                slug, display, *_ = line.rstrip("\n").split("|")
                entries.append((slug, display))

    missing = [slug for slug, _ in entries if not (args.metrics_dir / f"{slug}.metrics.json").is_file()]
    if missing:
        message = f"Waiting for {len(missing)} metrics files: {', '.join(missing)}"
        if args.allow_incomplete:
            print(message)
            return
        raise SystemExit(message)

    rows = []
    for slug, display in tqdm(entries, desc="Collecting metrics", unit="model"):
        metrics = json.loads((args.metrics_dir / f"{slug}.metrics.json").read_text(encoding="utf-8"))
        rows.append((display, metrics["accuracy"], metrics["corpus_perplexity"]))

    lines = [
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Model & MMLU-Lite Score & Perplexity \\",
        r"\midrule",
        *(f"{latex_escape(name)} & {accuracy:.3f} & {perplexity:.2f} \\\\" for name, accuracy, perplexity in rows),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
