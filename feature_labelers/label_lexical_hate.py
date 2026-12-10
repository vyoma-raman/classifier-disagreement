#!/usr/bin/env python
"""Label lexical hate using a slur/profanity/insult lexicon."""

from __future__ import annotations

import argparse
from pathlib import Path

import feature_label_common as common


FEATURE = "lexical_hate"
DEFAULT_LEXICON = common.SCRIPT_DIR / "lexical_hate" / "badwords.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_source_args(parser)
    parser.add_argument("--lexicon", type=Path, default=DEFAULT_LEXICON)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.label_sources(args, feature=FEATURE, label_rows=common.label_with_lexicon(args))


if __name__ == "__main__":
    main()
