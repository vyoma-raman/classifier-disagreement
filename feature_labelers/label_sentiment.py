#!/usr/bin/env python
"""Label sentiment with CardiffNLP Twitter-RoBERTa."""

from __future__ import annotations

import argparse

import feature_label_common as common


FEATURE = "sentiment"
DEFAULT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_source_args(parser)
    common.add_transformer_args(parser, default_batch_size=32)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.label_sources(args, feature=FEATURE, label_rows=common.label_with_sentiment_model(args))


if __name__ == "__main__":
    main()
