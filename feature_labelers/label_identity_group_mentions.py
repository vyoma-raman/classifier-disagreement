#!/usr/bin/env python
"""Label identity-group mentions through a vLLM classification server."""

from __future__ import annotations

import argparse
from pathlib import Path

import feature_label_common as common


FEATURE = "identity_group_mentions"
HF_MODEL_DIR = common.SCRIPT_DIR / "identity" / "hf"
LABEL_COLUMNS = (
    "male",
    "female",
    "transgender",
    "heterosexual",
    "homosexual_gay_or_lesbian",
    "bisexual",
    "christian",
    "jewish",
    "muslim",
    "hindu",
    "buddhist",
    "atheist",
    "black",
    "white",
    "asian",
    "latino",
    "physical_disability",
    "intellectual_or_learning_disability",
    "psychiatric_or_mental_illness",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_source_args(parser)
    common.add_vllm_classification_args(
        parser,
        default_hf_model_dir=HF_MODEL_DIR,
        default_served_model_name=FEATURE,
        default_port=8011,
    )
    parser.add_argument("--adapter-dir", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    common.label_sources_with_vllm_classification(
        args,
        feature=FEATURE,
        label_names=LABEL_COLUMNS,
        include_identity=True,
    )


if __name__ == "__main__":
    main()
