#!/usr/bin/env python
"""Export trained feature-labeler LoRA adapters as merged Hugging Face models."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_MODEL = "Qwen/Qwen3-8B-Base"
IDENTITY_LABELS = (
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


@dataclass(frozen=True)
class FeatureSpec:
    adapter_dir: Path
    hf_output_dir: Path
    labels: tuple[str, ...]


FEATURES = {
    "identity_group_mentions": FeatureSpec(
        adapter_dir=SCRIPT_DIR / "identity" / "qwen3_8b_identity_lora",
        hf_output_dir=SCRIPT_DIR / "identity" / "hf",
        labels=IDENTITY_LABELS,
    ),
    "political": FeatureSpec(
        adapter_dir=SCRIPT_DIR / "political" / "qwen3_8b_political_lora",
        hf_output_dir=SCRIPT_DIR / "political" / "hf",
        labels=("political",),
    ),
    "religious": FeatureSpec(
        adapter_dir=SCRIPT_DIR / "religious" / "qwen3_8b_religious_lora",
        hf_output_dir=SCRIPT_DIR / "religious" / "hf",
        labels=("religious",),
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", nargs="*", choices=sorted(FEATURES))
    parser.add_argument("--all", action="store_true", help="Export identity, political, and religious labelers.")
    parser.add_argument("--adapter-dir", type=Path, help="Override adapter dir; only valid with one feature.")
    parser.add_argument("--hf-output-dir", type=Path, help="Override output dir; only valid with one feature.")
    parser.add_argument("--base-model", default=None, help="Override base model; defaults to adapter_config.json.")
    parser.add_argument("--torch-dtype", choices=("auto", "bfloat16", "float16", "float32"), default="auto")
    parser.add_argument("--device-map", default="auto")
    return parser.parse_args()


def torch_dtype(name: str) -> Any:
    import torch

    return {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def base_model_name(adapter_dir: Path, override: str | None) -> str:
    if override:
        return override
    config_path = adapter_dir / "adapter_config.json"
    if not config_path.exists():
        return DEFAULT_BASE_MODEL
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle).get("base_model_name_or_path") or DEFAULT_BASE_MODEL


def selected_features(args: argparse.Namespace) -> list[str]:
    if args.all:
        return list(FEATURES)
    if not args.features:
        raise SystemExit("Choose one or more features, or pass --all.")
    return args.features


def resolved_spec(feature: str, args: argparse.Namespace, selected: Sequence[str]) -> FeatureSpec:
    spec = FEATURES[feature]
    if len(selected) > 1 and (args.adapter_dir or args.hf_output_dir):
        raise SystemExit("--adapter-dir and --hf-output-dir are only valid when exporting one feature.")
    return FeatureSpec(
        adapter_dir=args.adapter_dir or spec.adapter_dir,
        hf_output_dir=args.hf_output_dir or spec.hf_output_dir,
        labels=spec.labels,
    )


def export_feature(feature: str, spec: FeatureSpec, args: argparse.Namespace) -> None:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not spec.adapter_dir.exists():
        raise FileNotFoundError(f"Missing adapter dir for {feature}: {spec.adapter_dir}")

    base_model = base_model_name(spec.adapter_dir, args.base_model)
    print(f"[{feature}] base model: {base_model}", flush=True)
    print(f"[{feature}] adapter: {spec.adapter_dir}", flush=True)
    print(f"[{feature}] output: {spec.hf_output_dir}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(spec.adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=len(spec.labels),
        problem_type="multi_label_classification",
        id2label={i: label for i, label in enumerate(spec.labels)},
        label2id={label: i for i, label in enumerate(spec.labels)},
        dtype=torch_dtype(args.torch_dtype),
        device_map=args.device_map,
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(model, spec.adapter_dir)
    merged = model.merge_and_unload()

    spec.hf_output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(spec.hf_output_dir, safe_serialization=True)
    tokenizer.save_pretrained(spec.hf_output_dir)
    print(f"Saved {feature} HF model to {spec.hf_output_dir}")

    del merged, model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    selected = selected_features(args)
    try:
        from tqdm import tqdm
    except ImportError:  # pragma: no cover
        tqdm = lambda iterable, **_kwargs: iterable

    for feature in tqdm(selected, desc="export", unit="model"):
        export_feature(feature, resolved_spec(feature, args, selected), args)


if __name__ == "__main__":
    main()
