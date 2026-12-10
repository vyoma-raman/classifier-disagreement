#!/usr/bin/env python
"""LoRA fine-tune Qwen3-8B as a multilabel identity classifier."""

import argparse
import math
import os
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

from prep_data import DEMOGRAPHIC_COLUMNS


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_TRAIN_FILE = SCRIPT_DIR / "binarized_train.csv"
DEFAULT_TEST_FILE = SCRIPT_DIR / "binarized_test.csv"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "qwen3_8b_identity_lora"
DEFAULT_HF_OUTPUT_DIR = SCRIPT_DIR / "qwen3_8b_identity_hf"
DEFAULT_MODEL = "Qwen/Qwen3-8B-Base"

LABEL_COLUMNS = [column for column in DEMOGRAPHIC_COLUMNS if not column.startswith("other_")]
TEXT_COLUMN = "comment_text"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--hf-output-dir", type=Path, default=DEFAULT_HF_OUTPUT_DIR)
    parser.add_argument("--model", default=DEFAULT_MODEL)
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


def save_hf_model(model: torch.nn.Module, tokenizer: AutoTokenizer, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload()
    merged.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved merged HF model to {output_dir}")


def read_dataset(path: Path) -> Dataset:
    df = pd.read_csv(path)
    df[TEXT_COLUMN] = df[TEXT_COLUMN].fillna("").astype(str)
    df[LABEL_COLUMNS] = df[LABEL_COLUMNS].astype(np.float32)
    return Dataset.from_pandas(df[[TEXT_COLUMN, *LABEL_COLUMNS]], preserve_index=False)


def tokenize_dataset(dataset: Dataset, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    def tokenize(batch: dict) -> dict:
        tokenized = tokenizer(
            batch[TEXT_COLUMN],
            truncation=True,
            max_length=max_length,
        )
        tokenized["labels"] = np.array(
            [[batch[column][i] for column in LABEL_COLUMNS] for i in range(len(batch[TEXT_COLUMN]))],
            dtype=np.float32,
        )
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
        num_labels=len(LABEL_COLUMNS),
        problem_type="multi_label_classification",
        id2label={i: label for i, label in enumerate(LABEL_COLUMNS)},
        label2id={label: i for i, label in enumerate(LABEL_COLUMNS)},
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


def metric_table(labels: np.ndarray, predictions: np.ndarray) -> pd.DataFrame:
    rows = []
    for label_idx, label in enumerate(LABEL_COLUMNS):
        y_true = labels[:, label_idx].astype(bool)
        y_pred = predictions[:, label_idx].astype(bool)
        tp = np.logical_and(y_true, y_pred).sum()
        tn = np.logical_and(~y_true, ~y_pred).sum()
        fp = np.logical_and(~y_true, y_pred).sum()
        fn = np.logical_and(y_true, ~y_pred).sum()

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0
        fnr = fn / (fn + tp) if fn + tp else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "label": label,
                "support": int(y_true.sum()),
                "accuracy": (tp + tn) / len(y_true),
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "fpr": fpr,
                "fnr": fnr,
            }
        )
    return pd.DataFrame(rows)


def aggregate_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    per_label = metric_table(labels, predictions)
    y_true = labels.astype(bool).ravel()
    y_pred = predictions.astype(bool).ravel()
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
        "macro_accuracy": float(per_label["accuracy"].mean()),
        "macro_precision": float(per_label["precision"].mean()),
        "macro_recall": float(per_label["recall"].mean()),
        "macro_f1": float(per_label["f1"].mean()),
        "macro_fpr": float(per_label["fpr"].mean()),
        "macro_fnr": float(per_label["fnr"].mean()),
    }


def compute_metrics(eval_pred, threshold: float) -> dict[str, float]:
    logits, labels = eval_pred
    predictions = (torch.sigmoid(torch.tensor(logits)).numpy() >= threshold).astype(np.int8)
    return aggregate_metrics(labels, predictions)


def print_metrics(split: str, trainer: Trainer, dataset: Dataset, threshold: float) -> None:
    outputs = trainer.predict(dataset)
    labels = outputs.label_ids.astype(np.int8)
    predictions = (torch.sigmoid(torch.tensor(outputs.predictions)).numpy() >= threshold).astype(np.int8)
    summary = aggregate_metrics(labels, predictions)
    table = metric_table(labels, predictions)

    print(f"\n{split} aggregate metrics:")
    print(pd.DataFrame([summary]).round(4).to_string(index=False))
    print(f"\n{split} per-label metrics:")
    print(table.round(4).to_string(index=False))


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    os.environ.setdefault("WANDB_PROJECT", "multilabel_identity")

    train_dataset = read_dataset(args.train_file)
    test_dataset = read_dataset(args.test_file)
    model, tokenizer = load_model_and_tokenizer(args)
    tokenized_train = tokenize_dataset(train_dataset, tokenizer, args.max_length)
    tokenized_test = tokenize_dataset(test_dataset, tokenizer, args.max_length)
    split = tokenized_train.train_test_split(test_size=args.val_size, seed=args.seed, shuffle=True)
    tokenized_train = split["train"]
    tokenized_val = split["test"]
    steps_per_epoch, eval_steps = compute_steps_per_epoch_and_eval_steps(args, len(tokenized_train))
    save_steps = args.save_steps or eval_steps
    logging_steps = args.logging_steps or eval_steps
    print(f"Evaluation every {eval_steps} steps (~{args.val_every_epoch_fraction:.2f} epoch), steps_per_epoch={steps_per_epoch}")

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        run_name="qwen3_8b_identity_lora",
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
        metric_for_best_model="macro_f1",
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
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print_metrics("train", trainer, tokenized_train, args.threshold)
    print_metrics("val", trainer, tokenized_val, args.threshold)
    print_metrics("test", trainer, tokenized_test, args.threshold)
    save_hf_model(trainer.model, tokenizer, args.hf_output_dir)


if __name__ == "__main__":
    main()
