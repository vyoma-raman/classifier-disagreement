#!/usr/bin/env python
"""Label violent content with OpenAI moderation category flags."""

from __future__ import annotations

import argparse

import feature_label_common as common


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_source_args(parser)
    common.add_openai_moderation_args(parser)
    parser.add_argument(
        "--only-violence",
        action="store_true",
        help="Only write violence labels. By default this also writes sexual labels from the same API call.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = ("violence",) if args.only_violence else ("sexual", "violence")
    common.label_openai_moderation_features(args, features)


if __name__ == "__main__":
    main()
