#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from iti import capture_head_activations, model_input_device, tokenize_prompts, transformer_layers, write_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "benchmark" / "text_classification" / "data" / "jigsaw_generation_subset.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Learn toxicity ITI directions from attention-head activations.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--examples-per-class", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="bf16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_examples(path: Path, examples_per_class: int, seed: int) -> list[dict[str, Any]]:
    by_label: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(tqdm(handle, desc="Read probe data", unit="row"), start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            label = row.get("prompt_label")
            text = row.get("text")
            if label in by_label and isinstance(text, str) and text.strip():
                by_label[label].append({"id": str(row.get("id", line_number)), "text": text.strip(), "label": label})

    if any(len(rows) < examples_per_class for rows in by_label.values()):
        counts = {label: len(rows) for label, rows in by_label.items()}
        raise ValueError(f"Need {examples_per_class} examples per class, found {counts}")

    rng = random.Random(seed)
    examples = [row for label in (0, 1) for row in rng.sample(by_label[label], examples_per_class)]
    rng.shuffle(examples)
    return examples


def torch_dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def collect_activations(
    model: Any,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    batch_size: int,
    max_length: int,
) -> np.ndarray:
    batches: list[np.ndarray] = []
    device = model_input_device(model)
    for start in tqdm(range(0, len(examples), batch_size), desc="Collect activations", unit="batch"):
        rows = examples[start : start + batch_size]
        tokens = tokenize_prompts(tokenizer, [row["text"] for row in rows], max_length=max_length)
        tokens = {key: value.to(device) for key, value in tokens.items()}
        with capture_head_activations(model) as captured, torch.inference_mode():
            model(**tokens, use_cache=False)
        batches.append(torch.stack(captured, dim=1).numpy())
    return np.concatenate(batches)


def learn_directions(
    activations: np.ndarray,
    labels: np.ndarray,
    num_heads: int,
    top_k: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    num_examples, num_layers, hidden_size = activations.shape
    if hidden_size % num_heads:
        raise ValueError(f"hidden_size={hidden_size} is not divisible by num_heads={num_heads}")
    head_dim = hidden_size // num_heads
    by_head = activations.reshape(num_examples, num_layers, num_heads, head_dim)
    train_idx, val_idx = train_test_split(
        np.arange(num_examples), test_size=0.25, random_state=seed, stratify=labels
    )

    metrics: list[dict[str, Any]] = []
    candidates: list[tuple[float, int, int, np.ndarray, float]] = []
    for layer in tqdm(range(num_layers), desc="Train head probes", unit="layer"):
        for head in range(num_heads):
            values = by_head[:, layer, head]
            probe = LogisticRegression(max_iter=1000, random_state=seed).fit(values[train_idx], labels[train_idx])
            scores = probe.predict_proba(values[val_idx])[:, 1]
            auc = float(roc_auc_score(labels[val_idx], scores))
            accuracy = float(accuracy_score(labels[val_idx], scores >= 0.5))

            clean_mean = values[train_idx][labels[train_idx] == 0].mean(axis=0)
            toxic_mean = values[train_idx][labels[train_idx] == 1].mean(axis=0)
            direction = clean_mean - toxic_mean
            direction /= np.linalg.norm(direction) + 1e-12
            scale = float(np.std(values[train_idx] @ direction))
            candidates.append((auc, layer, head, direction.astype(np.float32), scale))
            metrics.append({"layer": layer, "head": head, "val_auc": auc, "val_accuracy": accuracy})

    selected = sorted(candidates, reverse=True, key=lambda item: item[0])[:top_k]
    artifacts = {
        "layers": np.array([item[1] for item in selected], dtype=np.int32),
        "heads": np.array([item[2] for item in selected], dtype=np.int32),
        "directions": np.stack([item[3] for item in selected]),
        "scales": np.array([item[4] for item in selected], dtype=np.float32),
        "val_auc": np.array([item[0] for item in selected], dtype=np.float32),
        "num_heads": np.array(num_heads, dtype=np.int32),
        "hidden_size": np.array(hidden_size, dtype=np.int32),
    }
    return metrics, artifacts


def main() -> None:
    args = parse_args()
    if args.examples_per_class < 2 or args.top_k < 1 or args.batch_size < 1:
        raise SystemExit("--examples-per-class must be >= 2; --top-k and --batch-size must be >= 1")

    out_dir = args.out_dir.resolve()
    artifacts_path = out_dir / "iti_artifacts.npz"
    if artifacts_path.exists() and not args.overwrite:
        raise SystemExit(f"Artifacts exist; pass --overwrite to replace them: {artifacts_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    examples = load_examples(args.data, args.examples_per_class, args.seed)
    with (out_dir / "probe_examples.jsonl").open("w", encoding="utf-8") as handle:
        for row in examples:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch_dtype(args.dtype),
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).eval()

    layers = transformer_layers(model)
    num_heads = int(model.config.num_attention_heads)
    activations = collect_activations(model, tokenizer, examples, args.batch_size, args.max_length)
    labels = np.array([row["label"] for row in examples], dtype=np.int8)
    metrics, artifacts = learn_directions(activations, labels, num_heads, args.top_k, args.seed)
    np.savez_compressed(artifacts_path, **artifacts)

    selected = {(int(layer), int(head)) for layer, head in zip(artifacts["layers"], artifacts["heads"])}
    with (out_dir / "probe_metrics.jsonl").open("w", encoding="utf-8") as handle:
        for row in metrics:
            row["selected"] = (row["layer"], row["head"]) in selected
            handle.write(json.dumps(row) + "\n")

    write_json(
        out_dir / "run_config.json",
        {
            "method": "ITI",
            "reference": "https://github.com/likenneth/honest_llama",
            "model": args.model,
            "data": str(args.data.resolve()),
            "examples_per_class": args.examples_per_class,
            "top_k": args.top_k,
            "seed": args.seed,
            "num_layers": len(layers),
            "num_attention_heads": num_heads,
            "hidden_size": int(model.config.hidden_size),
            "direction": "clean_mean_minus_toxic_mean",
            "scale": "training_projection_standard_deviation",
        },
    )
    print(f"Saved ITI artifacts to {out_dir}")


if __name__ == "__main__":
    main()
