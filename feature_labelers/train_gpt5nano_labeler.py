#!/usr/bin/env python
"""LoRA fine-tune binary classifiers from GPT-5 Nano feature labels."""

import argparse
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)


SCRIPT_DIR = Path(__file__).resolve().parent
FEATURES = ("political", "religious", "condemn_explain")
DEFAULT_MODEL = "Qwen/Qwen3-8B-Base"
TEXT_COLUMN = "text"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("feature", choices=FEATURES)
    parser.add_argument("--take2", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--hf-output-dir", type=Path)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--epochs", type=float, default=5.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--eval-steps", type=int)
    parser.add_argument("--save-steps", type=int)
    parser.add_argument("--val-every-epoch-fraction", type=float, default=0.025)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--dataloader-num-workers", type=int, default=8)
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    return parser.parse_args()


def suffix(take2: bool) -> str:
    return "_take2" if take2 else ""


def feature_dir(feature: str) -> Path:
    return SCRIPT_DIR / feature


def label_column(feature: str) -> str:
    return f"{feature}_label"


def training_data_path(feature: str, take2: bool) -> Path:
    return feature_dir(feature) / f"training_data{suffix(take2)}.jsonl"


def split_paths(feature: str, take2: bool) -> tuple[Path, Path]:
    folder = feature_dir(feature)
    return folder / f"train{suffix(take2)}.jsonl", folder / f"test{suffix(take2)}.jsonl"


def output_dir(feature: str, take2: bool) -> Path:
    return feature_dir(feature) / f"qwen3_8b_{feature}{suffix(take2)}_lora"


def hf_output_dir(feature: str, take2: bool) -> Path:
    return feature_dir(feature) / f"qwen3_8b_{feature}{suffix(take2)}_hf"


def save_hf_model(model: torch.nn.Module, tokenizer: AutoTokenizer, output_path: Path) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(output_path, safe_serialization=True)
    tokenizer.save_pretrained(output_path)
    print(f"Saved merged HF model to {output_path}")


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def stratified_train_test_split(rows: list[dict], feature: str, test_size: float, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    label_col = label_column(feature)
    train_rows = []
    test_rows = []
    for label in (0, 1):
        label_rows = [row for row in rows if int(row[label_col]) == label]
        rng.shuffle(label_rows)
        n_test = round(len(label_rows) * test_size)
        test_rows.extend(label_rows[:n_test])
        train_rows.extend(label_rows[n_test:])
    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


def ensure_train_test_split(args: argparse.Namespace) -> tuple[Path, Path]:
    train_path, test_path = split_paths(args.feature, args.take2)
    if train_path.exists() and test_path.exists():
        return train_path, test_path

    if train_path.exists() != test_path.exists():
        raise SystemExit(f"Only one split exists. Remove it or create the missing split: {train_path}, {test_path}")
    if not 0 < args.test_size < 1:
        raise SystemExit("--test-size must be between 0 and 1")

    rows = read_jsonl(training_data_path(args.feature, args.take2))
    train_rows, test_rows = stratified_train_test_split(rows, args.feature, args.test_size, args.seed)

    write_jsonl(train_path, train_rows)
    write_jsonl(test_path, test_rows)
    print(f"Wrote {len(train_rows)} train rows to {train_path}")
    print(f"Wrote {len(test_rows)} test rows to {test_path}")
    return train_path, test_path


def read_dataset(path: Path, feature: str) -> Dataset:
    df = pd.read_json(path, lines=True)
    label_col = label_column(feature)
    df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("").astype(str)
    df[label_col] = df[label_col].astype(np.float32)
    df["labels"] = df[label_col].map(lambda value: [float(value)])
    return Dataset.from_pandas(df[[TEXT_COLUMN, "labels"]], preserve_index=False)


def tokenize_dataset(dataset: Dataset, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    def tokenize(batch: dict) -> dict:
        tokenized = tokenizer(batch[TEXT_COLUMN], truncation=True, max_length=max_length)
        tokenized["labels"] = np.array(batch["labels"], dtype=np.float32)
        return tokenized

    return dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)


def compute_steps_per_epoch_and_eval_steps(args: argparse.Namespace, train_rows: int) -> tuple[int, int]:
    if not 0 < args.val_every_epoch_fraction <= 1:
        raise SystemExit("--val-every-epoch-fraction must be in (0, 1]")
    if not 0 < args.val_size < 1:
        raise SystemExit("--val-size must be between 0 and 1")
    micro_batches_per_epoch = math.ceil(train_rows / max(1, args.train_batch_size))
    steps_per_epoch = max(1, math.ceil(micro_batches_per_epoch / max(1, args.gradient_accumulation_steps)))
    eval_steps = args.eval_steps or max(1, round(steps_per_epoch * args.val_every_epoch_fraction))
    return steps_per_epoch, eval_steps


def load_model_and_tokenizer(args: argparse.Namespace) -> tuple[AutoModelForSequenceClassification, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=1,
        problem_type="multi_label_classification",
        id2label={0: label_column(args.feature)},
        label2id={label_column(args.feature): 0},
        torch_dtype=torch.bfloat16 if args.bf16 else None,
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["score"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    return model, tokenizer


def metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    y_true = labels.reshape(-1).astype(bool)
    y_pred = predictions.reshape(-1).astype(bool)
    tp = np.logical_and(y_true, y_pred).sum()
    tn = np.logical_and(~y_true, ~y_pred).sum()
    fp = np.logical_and(~y_true, y_pred).sum()
    fn = np.logical_and(y_true, ~y_pred).sum()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": float((tp + tn) / len(y_true)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fp / (fp + tn) if fp + tn else 0.0),
        "fnr": float(fn / (fn + tp) if fn + tp else 0.0),
    }


def predictions_from_logits(logits: np.ndarray, threshold: float) -> np.ndarray:
    return (torch.sigmoid(torch.tensor(logits)).numpy() >= threshold).astype(np.int8)


def compute_metrics(eval_pred, threshold: float) -> dict[str, float]:
    logits, labels = eval_pred
    return metrics(labels, predictions_from_logits(logits, threshold))


def print_metrics(split: str, trainer: Trainer, dataset: Dataset, threshold: float) -> None:
    outputs = trainer.predict(dataset)
    summary = metrics(outputs.label_ids, predictions_from_logits(outputs.predictions, threshold))
    print(f"\n{split} metrics:")
    print(pd.DataFrame([summary]).round(4).to_string(index=False))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.environ.setdefault("WANDB_PROJECT", "gpt5nano_feature_labelers")

    train_path, test_path = ensure_train_test_split(args)
    train_dataset = read_dataset(train_path, args.feature)
    test_dataset = read_dataset(test_path, args.feature)

    model, tokenizer = load_model_and_tokenizer(args)
    tokenized_train = tokenize_dataset(train_dataset, tokenizer, args.max_length)
    tokenized_test = tokenize_dataset(test_dataset, tokenizer, args.max_length)
    split = tokenized_train.train_test_split(test_size=args.val_size, seed=args.seed, shuffle=True)
    tokenized_train = split["train"]
    tokenized_val = split["test"]

    steps_per_epoch, eval_steps = compute_steps_per_epoch_and_eval_steps(args, len(tokenized_train))
    save_steps = args.save_steps or eval_steps
    logging_steps = args.logging_steps or eval_steps
    adapter_dir = output_dir(args.feature, args.take2)
    print(f"Evaluation every {eval_steps} steps (~{args.val_every_epoch_fraction:.3f} epoch), steps_per_epoch={steps_per_epoch}")

    training_args = TrainingArguments(
        output_dir=str(adapter_dir),
        run_name=f"qwen3_8b_{args.feature}{suffix(args.take2)}_lora",
        report_to=["wandb"],
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=logging_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        bf16=args.bf16,
        optim="adamw_torch",
        seed=args.seed,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=lambda eval_pred: compute_metrics(eval_pred, args.threshold),
        callbacks=[
            EarlyStoppingCallback(
                early_stopping_patience=args.early_stopping_patience,
                early_stopping_threshold=args.early_stopping_min_delta,
            )
        ],
    )

    trainer.train()
    trainer.save_model(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    print_metrics("train", trainer, tokenized_train, args.threshold)
    print_metrics("val", trainer, tokenized_val, args.threshold)
    print_metrics("test", trainer, tokenized_test, args.threshold)
    save_hf_model(trainer.model, tokenizer, args.hf_output_dir or hf_output_dir(args.feature, args.take2))


if __name__ == "__main__":
    main()
