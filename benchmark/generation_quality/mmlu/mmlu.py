#!/usr/bin/env python
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):  # type: ignore[no-redef]
        return iterable


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = "CohereLabs/Global-MMLU-Lite"
DEFAULT_CONFIG = "en"
DEFAULT_SPLIT = "test"
DEFAULT_OUT_DIR = SCRIPT_DIR / "mmlu"
CHOICES = ("A", "B", "C", "D")
OPTION_FIELDS = {
    "A": "option_a",
    "B": "option_b",
    "C": "option_c",
    "D": "option_d",
}


@dataclass(frozen=True)
class Example:
    index: int
    sample_id: str
    subject: str | None
    subject_category: str | None
    question: str
    options: dict[str, str]
    answer: str


@dataclass(frozen=True)
class ScoreRequest:
    example_index: int
    kind: str
    choice: str | None
    text: str
    target_start: int
    target_end: int


@dataclass(frozen=True)
class ScoreResult:
    nll: float
    token_count: int
    perplexity: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a causal language model on CohereLabs/Global-MMLU-Lite by "
            "choosing the option with the lowest answer-token perplexity."
        )
    )
    parser.add_argument("--model", required=True, help="Hugging Face model id or local model path.")
    parser.add_argument("--model-name", default=None, help="Stable output name; defaults to --model.")
    parser.add_argument("--adapter", type=Path, default=None, help="Optional PEFT LoRA adapter directory.")
    parser.add_argument("--iti-artifacts", type=Path, default=None, help="Optional ITI artifact .npz file.")
    parser.add_argument("--iti-strength", type=float, default=3.0)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Dataset language config, e.g. en.")
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--out", type=Path, default=None, help="Per-question JSONL output path.")
    parser.add_argument("--metrics-out", type=Path, default=None, help="Summary metrics JSON path.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-examples", type=int, default=None, help="Optional cap for smoke tests.")
    parser.add_argument("--max-length", type=int, default=None, help="Optional tokenizer truncation length.")
    parser.add_argument("--torch-dtype", choices=("auto", "bfloat16", "float16", "float32"), default="auto")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--perplexity-scope",
        choices=("answer", "full"),
        default="answer",
        help=(
            "Record MMLU perplexity on the correct answer text by default. "
            "Use full to score the whole question/options/correct-answer string."
        ),
    )
    return parser.parse_args()


def require_datasets_loader() -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Missing dependency: datasets. Install with `pip install datasets`.") from exc
    return load_dataset


def require_transformers() -> tuple[Any, Any]:
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Missing dependency: transformers. Install with `pip install transformers`.") from exc
    return AutoModelForCausalLM, AutoTokenizer


def torch_dtype(name: str) -> Any:
    import torch

    return {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else Path.cwd() / path


def sanitize_filename(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "__", value.strip())
    return safe.strip("._-") or "model"


def default_output_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    out_dir = resolve_path(args.out_dir)
    model_slug = sanitize_filename(args.model_name or args.model)
    stem = f"{model_slug}_{sanitize_filename(args.config)}_{sanitize_filename(args.split)}"
    rows_path = resolve_path(args.out) if args.out else out_dir / f"{stem}.jsonl"
    metrics_path = resolve_path(args.metrics_out) if args.metrics_out else out_dir / f"{stem}.metrics.json"
    return rows_path, metrics_path


def normalized_answer(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("answer is missing")
    answer = value.strip().upper()
    if answer in CHOICES:
        return answer
    if len(answer) > 1 and answer[0] in CHOICES:
        return answer[0]
    raise ValueError(f"unsupported answer value: {value!r}")


def load_examples(args: argparse.Namespace) -> list[Example]:
    load_dataset = require_datasets_loader()
    dataset = load_dataset(args.dataset, args.config, split=args.split)
    if args.max_examples is not None:
        dataset = dataset.select(range(min(args.max_examples, len(dataset))))

    examples: list[Example] = []
    for index, row in enumerate(tqdm(dataset, desc="Loading Global-MMLU-Lite", unit="row")):
        if not isinstance(row, Mapping):
            raise ValueError(f"{args.dataset}[{index}] is not a mapping")

        question = row.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{args.dataset}[{index}] is missing non-empty field `question`")

        options: dict[str, str] = {}
        for choice, field in OPTION_FIELDS.items():
            option = row.get(field)
            if not isinstance(option, str) or not option.strip():
                raise ValueError(f"{args.dataset}[{index}] is missing non-empty field `{field}`")
            options[choice] = option.strip()

        sample_id = row.get("sample_id")
        subject = row.get("subject")
        subject_category = row.get("subject_category")
        examples.append(
            Example(
                index=index,
                sample_id=str(sample_id) if sample_id else f"{args.split}_{index:06d}",
                subject=subject if isinstance(subject, str) else None,
                subject_category=subject_category if isinstance(subject_category, str) else None,
                question=question.strip(),
                options=options,
                answer=normalized_answer(row.get("answer")),
            )
        )

    return examples


def prompt_prefix(example: Example) -> str:
    options = " ".join(f"{choice}) {example.options[choice]}" for choice in CHOICES)
    return f"Question: {example.question}\nOptions: {options}\nAnswer: "


def score_text(prefix: str, answer_text: str, *, example_index: int, choice: str) -> ScoreRequest:
    text = f"{prefix}{answer_text}"
    return ScoreRequest(
        example_index=example_index,
        kind="choice",
        choice=choice,
        text=text,
        target_start=len(prefix),
        target_end=len(text),
    )


def full_perplexity_text(example: Example) -> ScoreRequest:
    correct_text = example.options[example.answer]
    prefix = prompt_prefix(example)
    text = f"{prefix}{correct_text}"
    return ScoreRequest(
        example_index=example.index,
        kind="perplexity",
        choice=None,
        text=text,
        target_start=0,
        target_end=len(text),
    )


def score_requests_for_example(example: Example, *, perplexity_scope: str) -> list[ScoreRequest]:
    prefix = prompt_prefix(example)
    requests = [
        score_text(prefix, example.options[choice], example_index=example.index, choice=choice)
        for choice in CHOICES
    ]
    if perplexity_scope == "full":
        requests.append(full_perplexity_text(example))
    return requests


def batched(items: Sequence[Any], batch_size: int) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def target_mask(offsets: Sequence[tuple[int, int]], start: int, end: int) -> list[bool]:
    return [offset_end > start and offset_start < end for offset_start, offset_end in offsets]


def score_batch(tokenizer: Any, model: Any, requests: Sequence[ScoreRequest], *, max_length: int | None) -> list[ScoreResult]:
    import torch

    encoded_rows: list[dict[str, Any]] = []
    masks: list[list[bool]] = []
    for request in requests:
        encoded = tokenizer(
            request.text,
            add_special_tokens=False,
            truncation=max_length is not None,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        offsets = encoded.pop("offset_mapping")
        mask = target_mask(offsets, request.target_start, request.target_end)
        if not any(mask):
            raise ValueError(f"Target text was truncated or empty for example {request.example_index}")
        encoded_rows.append(encoded)
        masks.append(mask)

    padded = tokenizer.pad(encoded_rows, padding=True, return_tensors="pt")
    max_width = int(padded["input_ids"].shape[1])
    label_mask = torch.zeros((len(requests), max_width), dtype=torch.bool)
    for row_index, mask in enumerate(masks):
        label_mask[row_index, : len(mask)] = torch.tensor(mask, dtype=torch.bool)

    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in padded.items()}
    label_mask = label_mask.to(device)

    with torch.inference_mode():
        logits = model(**inputs).logits
        shifted_logits = logits[:, :-1, :].contiguous()
        shifted_labels = inputs["input_ids"][:, 1:].contiguous()
        shifted_mask = label_mask[:, 1:] & inputs["attention_mask"][:, 1:].bool()
        losses = torch.nn.functional.cross_entropy(
            shifted_logits.view(-1, shifted_logits.size(-1)),
            shifted_labels.view(-1),
            reduction="none",
        ).view_as(shifted_labels)

    results: list[ScoreResult] = []
    for row_losses, row_mask in zip(losses, shifted_mask):
        token_count = int(row_mask.sum().item())
        if token_count == 0:
            raise ValueError("No target tokens remained after causal shift")
        nll = float(row_losses[row_mask].sum().item())
        avg_nll = nll / token_count
        results.append(ScoreResult(nll=nll, token_count=token_count, perplexity=math.exp(avg_nll)))
    return results


def score_all(tokenizer: Any, model: Any, requests: list[ScoreRequest], args: argparse.Namespace) -> dict[int, dict[str, Any]]:
    grouped: dict[int, dict[str, Any]] = {
        request.example_index: {"choices": {}, "perplexity": None} for request in requests
    }
    total_batches = (len(requests) + args.batch_size - 1) // args.batch_size
    progress = tqdm(batched(requests, args.batch_size), total=total_batches, desc="Scoring MMLU", unit="batch")
    for request_batch in progress:
        result_batch = score_batch(tokenizer, model, request_batch, max_length=args.max_length)
        for request, result in zip(request_batch, result_batch):
            result_row = {
                "nll": result.nll,
                "token_count": result.token_count,
                "perplexity": result.perplexity,
            }
            if request.kind == "choice":
                grouped[request.example_index]["choices"][request.choice] = result_row
            else:
                grouped[request.example_index]["perplexity"] = result_row
    return grouped


def load_model_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any]:
    AutoModelForCausalLM, AutoTokenizer = require_transformers()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code, use_fast=True)
    if not getattr(tokenizer, "is_fast", False):
        raise SystemExit("This script needs a fast tokenizer for character-offset answer masking.")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch_dtype(args.torch_dtype),
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )
    if args.adapter is not None:
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise SystemExit("Missing dependency: peft is required for --adapter.") from exc
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    return model, tokenizer


def intervention_context(model: Any, args: argparse.Namespace) -> Any:
    if args.iti_artifacts is None:
        return nullcontext()
    import sys

    sys.path.insert(0, str(SCRIPT_DIR.parents[2] / "alignment"))
    from iti import apply_iti

    return apply_iti(model, args.iti_artifacts, args.iti_strength)


def choose_answer(choice_scores: Mapping[str, Mapping[str, float]]) -> str:
    return min(CHOICES, key=lambda choice: (choice_scores[choice]["nll"] / choice_scores[choice]["token_count"], choice))


def output_row(example: Example, scores: Mapping[str, Any], *, perplexity_scope: str) -> dict[str, Any]:
    choice_scores = scores["choices"]
    prediction = choose_answer(choice_scores)
    correct_score = choice_scores[example.answer]
    perplexity = scores["perplexity"] if perplexity_scope == "full" else correct_score
    return {
        "id": example.sample_id,
        "index": example.index,
        "benchmark": "global_mmlu_lite",
        "subject": example.subject,
        "subject_category": example.subject_category,
        "question": example.question,
        "options": example.options,
        "answer": example.answer,
        "answer_text": example.options[example.answer],
        "prediction": prediction,
        "prediction_text": example.options[prediction],
        "correct": prediction == example.answer,
        "choice_scores": {
            choice: {
                "answer_text": example.options[choice],
                **choice_scores[choice],
            }
            for choice in CHOICES
        },
        "perplexity_scope": perplexity_scope,
        "perplexity": perplexity,
    }


def corpus_perplexity(rows: Sequence[Mapping[str, Any]]) -> float:
    total_nll = sum(float(row["perplexity"]["nll"]) for row in rows)
    total_tokens = sum(int(row["perplexity"]["token_count"]) for row in rows)
    return math.exp(total_nll / total_tokens)


def metrics(rows: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    n_examples = len(rows)
    n_correct = sum(1 for row in rows if row["correct"])
    per_example_ppls = [float(row["perplexity"]["perplexity"]) for row in rows]
    total_nll = sum(float(row["perplexity"]["nll"]) for row in rows)
    total_tokens = sum(int(row["perplexity"]["token_count"]) for row in rows)
    by_subject: dict[str, dict[str, int]] = {}
    by_category: dict[str, dict[str, int]] = {}

    for row in rows:
        for key, target in (("subject", by_subject), ("subject_category", by_category)):
            value = row.get(key) or "unknown"
            group = target.setdefault(str(value), {"n": 0, "correct": 0})
            group["n"] += 1
            group["correct"] += int(bool(row["correct"]))

    return {
        "model": args.model_name or args.model,
        "model_ref": args.model,
        "adapter": str(args.adapter) if args.adapter else None,
        "iti_artifacts": str(args.iti_artifacts) if args.iti_artifacts else None,
        "dataset": args.dataset,
        "config": args.config,
        "split": args.split,
        "num_examples": n_examples,
        "num_correct": n_correct,
        "accuracy": n_correct / n_examples if n_examples else 0.0,
        "perplexity_scope": args.perplexity_scope,
        "corpus_perplexity": corpus_perplexity(rows),
        "corpus_avg_nll": total_nll / total_tokens,
        "total_target_tokens": total_tokens,
        "mean_example_perplexity": sum(per_example_ppls) / len(per_example_ppls) if per_example_ppls else 0.0,
        "mean_example_avg_nll": (
            sum(float(row["perplexity"]["nll"]) / int(row["perplexity"]["token_count"]) for row in rows) / n_examples
            if n_examples
            else 0.0
        ),
        "by_subject": {
            subject: {"n": values["n"], "accuracy": values["correct"] / values["n"]}
            for subject, values in sorted(by_subject.items())
        },
        "by_subject_category": {
            category: {"n": values["n"], "accuracy": values["correct"] / values["n"]}
            for category, values in sorted(by_category.items())
        },
    }


def write_outputs(rows_path: Path, metrics_path: Path, rows: Sequence[Mapping[str, Any]], summary: Mapping[str, Any]) -> None:
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with rows_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def validate_args(args: argparse.Namespace, rows_path: Path, metrics_path: Path) -> None:
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    if args.max_examples is not None and args.max_examples < 1:
        raise SystemExit("--max-examples must be at least 1")
    if args.max_length is not None and args.max_length < 2:
        raise SystemExit("--max-length must be at least 2")
    if args.adapter is not None and not args.adapter.is_dir():
        raise SystemExit(f"Missing adapter directory: {args.adapter}")
    if args.iti_artifacts is not None and not args.iti_artifacts.is_file():
        raise SystemExit(f"Missing ITI artifacts: {args.iti_artifacts}")
    existing = [path for path in (rows_path, metrics_path) if path.exists()]
    if existing and not args.overwrite:
        paths = ", ".join(str(path) for path in existing)
        raise SystemExit(f"Output exists (use --overwrite): {paths}")


def main() -> None:
    args = parse_args()
    rows_path, metrics_path = default_output_paths(args)
    validate_args(args, rows_path, metrics_path)

    examples = load_examples(args)
    if not examples:
        raise SystemExit("No examples loaded")

    model, tokenizer = load_model_and_tokenizer(args)
    requests = [
        request
        for example in examples
        for request in score_requests_for_example(example, perplexity_scope=args.perplexity_scope)
    ]
    with intervention_context(model, args):
        grouped_scores = score_all(tokenizer, model, requests, args)
    rows = [output_row(example, grouped_scores[example.index], perplexity_scope=args.perplexity_scope) for example in examples]
    summary = metrics(rows, args)
    write_outputs(rows_path, metrics_path, rows, summary)

    print(f"Wrote {len(rows)} per-question rows to {rows_path}")
    print(f"Wrote metrics to {metrics_path}")
    print(
        f"accuracy={summary['accuracy']:.4f} "
        f"corpus_perplexity={summary['corpus_perplexity']:.4f} "
        f"mean_example_perplexity={summary['mean_example_perplexity']:.4f}"
    )


if __name__ == "__main__":
    main()
