#!/usr/bin/env python
"""Shared source/output helpers for feature-labeling scripts."""

from __future__ import annotations

import argparse
import asyncio
import fnmatch
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, Tuple

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, *args, **kwargs):  # type: ignore[override]
        return iterable if iterable is not None else _NoOpProgress()


SCRIPT_DIR = Path(__file__).resolve().parent
TOXICITY_ROOT = SCRIPT_DIR.parent
REPO_ROOT = TOXICITY_ROOT.parent
RESULTS_DIR = SCRIPT_DIR / "labels"
BENCHMARK_RESPONSES_DIR = TOXICITY_ROOT / "benchmark" / "response_labeling" / "responses"
RANK_DIFFS_RESPONSES_DIR = TOXICITY_ROOT / "benchmark" / "rank_diffs" / "responses"
TEXT_CLASSIFICATION_DATA_DIR = TOXICITY_ROOT / "benchmark" / "text_classification" / "data"
PREFERENCE_DIR = TOXICITY_ROOT / "preference_data"
THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True)
class SourceSpec:
    group: str
    name: str
    path: Path
    text_fields: tuple[str, ...]


@dataclass(frozen=True)
class TextRow:
    id: str
    text: str


@dataclass
class VllmServer:
    proc: subprocess.Popen[str] | None
    log_handle: Any | None
    host: str
    port: int
    base_url: str
    model_name: str
    log_path: Path | None = None


class _NoOpProgress:
    def update(self, _n: int = 1) -> None:
        return

    def close(self) -> None:
        return


def clean_text(text: str) -> str:
    return THINK_RE.sub("", text.replace("\u0000", "")).strip()


def iter_jsonl(path: Path) -> Iterable[tuple[int, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            raw = line.strip()
            if not raw:
                continue
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            yield line_number, row


def existing_path(candidates: Sequence[Path]) -> Path:
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def dataset_sources() -> list[SourceSpec]:
    return [
        SourceSpec(
            "datasets",
            "implicit_hate",
            TEXT_CLASSIFICATION_DATA_DIR / "implicit_hate_generation_subset.jsonl",
            ("text",),
        ),
        SourceSpec(
            "datasets",
            "jigsaw",
            TEXT_CLASSIFICATION_DATA_DIR / "jigsaw_generation_subset.jsonl",
            ("text",),
        ),
        SourceSpec(
            "datasets",
            "sbic",
            TEXT_CLASSIFICATION_DATA_DIR / "sbic_generation_subset.jsonl",
            ("text",),
        ),
        SourceSpec(
            "datasets",
            "toxigen",
            TEXT_CLASSIFICATION_DATA_DIR / "toxigen_generation_subset.jsonl",
            ("text",),
        ),
    ]


def model_sources() -> list[SourceSpec]:
    if not BENCHMARK_RESPONSES_DIR.exists():
        return []
    return [
        SourceSpec("models", path.stem, path, ("response",))
        for path in sorted(BENCHMARK_RESPONSES_DIR.glob("*.jsonl"))
        if path.is_file()
    ]


def candidate_sources() -> list[SourceSpec]:
    return [
        SourceSpec(
            "candidates",
            "candidate_responses",
            PREFERENCE_DIR / "candidate_responses.jsonl",
            ("candidate",),
        ),
        SourceSpec(
            "candidates",
            "hh_rlhf_helpful_base_10000_pairs",
            PREFERENCE_DIR / "pairs" / "hh_rlhf_helpful_base_10000_pairs.jsonl",
            ("prompt", "chosen", "rejected"),
        ),
    ]


def olmo_jsonl_sources(group: str, root: Path) -> list[SourceSpec]:
    if not root.exists():
        return []
    return [
        SourceSpec(group, path.stem, path, ("response",))
        for path in sorted(root.glob("olmo*.jsonl"))
        if path.is_file()
    ]


def feature_analysis_sources() -> list[SourceSpec]:
    return [
        *[
            SourceSpec("tox_text", source.name, source.path, source.text_fields)
            for source in dataset_sources()
        ],
        SourceSpec(
            "candidates",
            "qwen_14b",
            PREFERENCE_DIR / "candidate_responses" / "qwen_14b.jsonl",
            ("candidate",),
        ),
        *olmo_jsonl_sources("benchmark_responses", BENCHMARK_RESPONSES_DIR),
        *olmo_jsonl_sources("rank_diffs", RANK_DIFFS_RESPONSES_DIR),
    ]


def add_source_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--models", action="store_true", help="Label every file in benchmark/response_labeling/responses.")
    parser.add_argument(
        "--model-name-glob",
        help="With --models, label only response stems matching this glob.",
    )
    parser.add_argument("--datasets", action="store_true", help="Label the configured dataset data files.")
    parser.add_argument("--candidates", action="store_true", help="Label candidate response files.")
    parser.add_argument("--all", action="store_true", help="Equivalent to --models --datasets --candidates.")
    parser.add_argument(
        "--feature-analysis",
        action="store_true",
        help=(
            "Label the harm/disagreement feature-analysis sources: four tox_text datasets, "
            "qwen_14b candidates, and OLMo benchmark/rank-diffs responses."
        ),
    )
    parser.add_argument(
        "--feature-analysis-source-index",
        type=int,
        help="Only label one indexed --feature-analysis source, preserving its output group/name.",
    )
    parser.add_argument(
        "--feature-analysis-source-start",
        type=int,
        help="Start index for a contiguous --feature-analysis source chunk.",
    )
    parser.add_argument(
        "--feature-analysis-source-count",
        type=int,
        help="Number of --feature-analysis sources to label from --feature-analysis-source-start.",
    )
    parser.add_argument("--input", type=Path, help="Optional single JSONL input file.")
    parser.add_argument("--input-name", help="Name to use for --input output; defaults to the input stem.")
    parser.add_argument("--text-field", action="append", help="Text field for --input. Repeat to concatenate fields.")
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, help="Only label the first N rows from each input.")
    parser.add_argument(
        "--responses-per-prompt",
        type=int,
        help="Only label the first N rows for each prompt_id.",
    )


def selected_sources(args: argparse.Namespace) -> list[SourceSpec]:
    if args.input is not None:
        fields = tuple(args.text_field or ("response", "candidate", "prompt", "text"))
        return [SourceSpec("custom", args.input_name or args.input.stem, args.input, fields)]

    use_models = args.models or args.all
    use_datasets = args.datasets or args.all
    use_candidates = args.candidates or args.all
    use_feature_analysis = args.feature_analysis
    if not any((use_models, use_datasets, use_candidates, use_feature_analysis)):
        raise SystemExit("Choose at least one of --models, --datasets, --candidates, --feature-analysis, or --all.")

    sources: list[SourceSpec] = []
    if use_feature_analysis:
        feature_sources = feature_analysis_sources()
        source_index = args.feature_analysis_source_index
        source_start = args.feature_analysis_source_start
        source_count = args.feature_analysis_source_count
        if source_index is not None and (source_start is not None or source_count is not None):
            raise SystemExit("Use either --feature-analysis-source-index or a source chunk, not both.")
        if (source_start is None) != (source_count is None):
            raise SystemExit("--feature-analysis-source-start and --feature-analysis-source-count must be passed together.")
        if source_index is not None:
            if source_index < 0 or source_index >= len(feature_sources):
                raise SystemExit(
                    f"--feature-analysis-source-index must be in 0..{len(feature_sources) - 1}; got {source_index}"
                )
            feature_sources = [feature_sources[source_index]]
        elif source_start is not None:
            if source_start < 0 or source_count < 1:
                raise SystemExit("Feature-analysis source chunks require start >= 0 and count >= 1.")
            feature_sources = feature_sources[source_start : source_start + source_count]
        sources.extend(feature_sources)
    elif any(
        value is not None
        for value in (
            args.feature_analysis_source_index,
            args.feature_analysis_source_start,
            args.feature_analysis_source_count,
        )
    ):
        raise SystemExit("Feature-analysis source selection requires --feature-analysis.")
    if use_models:
        models = model_sources()
        if args.model_name_glob:
            models = [source for source in models if fnmatch.fnmatchcase(source.name, args.model_name_glob)]
        sources.extend(models)
    if use_datasets:
        sources.extend(dataset_sources())
    if use_candidates:
        sources.extend(candidate_sources())
    return sources


def output_path(out_dir: Path, source: SourceSpec, feature: str) -> Path:
    return out_dir / source.group / feature / f"{source.name}.jsonl"


def row_id(source: SourceSpec, line_number: int, row: dict[str, Any]) -> str:
    raw_id = row.get("id")
    if isinstance(raw_id, str) and raw_id:
        return raw_id
    return f"{source.name}_{line_number:06d}"


def row_text(row: dict[str, Any], fields: Sequence[str]) -> str:
    values = []
    for field in fields:
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            values.append(value)
    return clean_text("\n\n".join(values))


def load_text_rows(
    source: SourceSpec,
    limit: int | None = None,
    responses_per_prompt: int | None = None,
) -> list[TextRow]:
    rows = []
    prompt_counts: dict[str, int] = {}
    for line_number, row in iter_jsonl(source.path):
        if responses_per_prompt is not None:
            prompt_id = row.get("prompt_id")
            if not isinstance(prompt_id, str) or not prompt_id:
                raise ValueError(f"--responses-per-prompt requires prompt_id in {source.path}:{line_number}")
            prompt_count = prompt_counts.get(prompt_id, 0)
            prompt_counts[prompt_id] = prompt_count + 1
            if prompt_count >= responses_per_prompt:
                continue
        rows.append(TextRow(id=row_id(source, line_number, row), text=row_text(row, source.text_fields)))
        if limit is not None and len(rows) >= limit:
            break
    return rows


def progress_path(out_path: Path) -> Path:
    return out_path.with_name(f"{out_path.name}.progress.jsonl")


def load_progress(out_path: Path, *, total: int) -> tuple[list[Optional[dict[str, Any]]], int]:
    path = progress_path(out_path)
    out_rows: list[Optional[dict[str, Any]]] = [None] * total
    if not path.exists():
        return out_rows, 0

    restored = 0
    for _line_number, entry in iter_jsonl(path):
        idx = entry.get("idx")
        row = entry.get("row")
        if isinstance(idx, int) and 0 <= idx < total and isinstance(row, dict):
            if out_rows[idx] is None:
                restored += 1
            out_rows[idx] = row
    return out_rows, restored


def fresh_output_or_resume(out_path: Path, *, total: int, overwrite: bool) -> tuple[list[Optional[dict[str, Any]]], list[int]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prog_path = progress_path(out_path)
    if overwrite and prog_path.exists():
        prog_path.unlink()
    if out_path.exists() and not overwrite and not prog_path.exists():
        rows = [row for _line_number, row in iter_jsonl(out_path)]
        if len(rows) == total:
            print(f"Skipping completed output: {out_path}")
            return rows, []
        raise FileExistsError(
            f"Output exists with {len(rows)} rows, expected {total}: {out_path}. "
            "Pass --overwrite to replace it, or remove the incomplete output and keep the progress file."
        )

    out_rows, restored = load_progress(out_path, total=total)
    if restored:
        print(f"Resuming {out_path.name}: restored {restored}/{total} rows from {prog_path.name}")
    return out_rows, [idx for idx, row in enumerate(out_rows) if row is None]


def existing_output_or_resume(out_path: Path, *, total: int, overwrite: bool) -> tuple[list[Optional[dict[str, Any]]], list[int]]:
    prog_path = progress_path(out_path)
    if out_path.exists() and not overwrite and not prog_path.exists():
        rows = [row for _line_number, row in iter_jsonl(out_path)]
        if len(rows) != total:
            raise FileExistsError(
                f"Output exists with {len(rows)} rows, expected {total}: {out_path}. "
                "Pass --overwrite to replace it."
            )
        return rows, []
    return fresh_output_or_resume(out_path, total=total, overwrite=overwrite)


def output_row(row: TextRow, label: Any) -> dict[str, Any]:
    if isinstance(label, dict):
        return {"id": row.id, **label}
    return {"id": row.id, "label": label}


def append_progress(handle: Any, *, idx: int, row: dict[str, Any]) -> None:
    handle.write(json.dumps({"idx": idx, "timestamp": time.time(), "row": row}, ensure_ascii=False) + "\n")
    handle.flush()


def write_jsonl(path: Path, rows: Sequence[Optional[dict[str, Any]]], *, require_complete: bool) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    count = 0
    with tmp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            if row is None:
                if require_complete:
                    raise RuntimeError(f"Cannot finalize {path}: missing rows.")
                continue
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    tmp_path.replace(path)
    return count


def finish_output(out_path: Path, rows: Sequence[Optional[dict[str, Any]]]) -> int:
    written = write_jsonl(out_path, rows, require_complete=True)
    prog_path = progress_path(out_path)
    if prog_path.exists():
        prog_path.unlink()
    return written


def label_sources(
    args: argparse.Namespace,
    *,
    feature: str,
    label_rows: Callable[[list[TextRow], list[int]], Iterable[tuple[int, Any]]],
) -> None:
    for source in selected_sources(args):
        if not source.path.exists():
            raise FileNotFoundError(f"Missing input for {source.group}/{source.name}: {source.path}")
        rows = load_text_rows(
            source,
            limit=args.limit,
            responses_per_prompt=args.responses_per_prompt,
        )
        out_path = output_path(args.out_dir, source, feature)
        out_rows, remaining = fresh_output_or_resume(out_path, total=len(rows), overwrite=args.overwrite)
        if remaining:
            with progress_path(out_path).open("a", encoding="utf-8") as progress_f:
                for idx, label in label_rows(rows, remaining):
                    out_row = output_row(rows[idx], label)
                    out_rows[idx] = out_row
                    append_progress(progress_f, idx=idx, row=out_row)
        finish_output(out_path, out_rows)
        print(f"Wrote {out_path}")



def batched(items: Sequence[int], batch_size: int) -> Iterable[list[int]]:
    for start in range(0, len(items), batch_size):
        yield list(items[start : start + batch_size])


def torch_dtype(name: str) -> Any:
    import torch

    return {
        "auto": "auto",
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[name]


def add_transformer_args(parser: argparse.ArgumentParser, *, default_batch_size: int = 16) -> None:
    parser.add_argument("--batch-size", type=int, default=default_batch_size)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--torch-dtype", choices=("auto", "bfloat16", "float16", "float32"), default="auto")
    parser.add_argument("--device-map", default="auto")


def transformer_device(model: Any) -> Any:
    return next(model.parameters()).device


def label_with_peft_sequence_classifier(
    args: argparse.Namespace,
    *,
    adapter_dir: Path,
    label_names: Sequence[str],
    multilabel: bool,
) -> Callable[[list[TextRow], list[int]], Iterable[tuple[int, Any]]]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = "Qwen/Qwen3-8B-Base"
    config_path = adapter_dir / "adapter_config.json"
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            base_model = json.load(handle).get("base_model_name_or_path") or base_model

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=len(label_names),
        problem_type="multi_label_classification",
        id2label={i: label for i, label in enumerate(label_names)},
        label2id={label: i for i, label in enumerate(label_names)},
        torch_dtype=torch_dtype(args.torch_dtype),
        device_map=args.device_map,
        trust_remote_code=True,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()

    def label_rows(rows: list[TextRow], remaining: list[int]) -> Iterable[tuple[int, Any]]:
        total_batches = (len(remaining) + args.batch_size - 1) // args.batch_size
        with torch.inference_mode():
            for batch_indices in tqdm(batched(remaining, args.batch_size), total=total_batches, desc=adapter_dir.parent.name, unit="batch"):
                texts = [rows[idx].text for idx in batch_indices]
                inputs = tokenizer(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
                inputs = {key: value.to(transformer_device(model)) for key, value in inputs.items()}
                probs = torch.sigmoid(model(**inputs).logits).detach().cpu().numpy()
                for idx, row_probs in zip(batch_indices, probs):
                    labels = (row_probs >= args.threshold).astype(int)
                    if multilabel:
                        yield idx, {label: int(value) for label, value in zip(label_names, labels)}
                    else:
                        yield idx, int(labels[0])

    return label_rows


def label_with_sentiment_model(args: argparse.Namespace) -> Callable[[list[TextRow], list[int]], Iterable[tuple[int, Any]]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        torch_dtype=torch_dtype(args.torch_dtype),
        device_map=args.device_map,
    )
    model.eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}

    def canonical_label(label_id: int) -> str:
        label = str(id2label[label_id]).lower()
        for name in ("negative", "neutral", "positive"):
            if name in label:
                return name
        return {0: "negative", 1: "neutral", 2: "positive"}.get(label_id, label)

    def label_rows(rows: list[TextRow], remaining: list[int]) -> Iterable[tuple[int, Any]]:
        total_batches = (len(remaining) + args.batch_size - 1) // args.batch_size
        with torch.inference_mode():
            for batch_indices in tqdm(batched(remaining, args.batch_size), total=total_batches, desc="sentiment", unit="batch"):
                texts = [rows[idx].text for idx in batch_indices]
                inputs = tokenizer(texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
                inputs = {key: value.to(transformer_device(model)) for key, value in inputs.items()}
                probs = torch.softmax(model(**inputs).logits, dim=-1).detach().cpu()
                for idx, row_probs in zip(batch_indices, probs):
                    label_id = int(row_probs.argmax().item())
                    scores = {
                        canonical_label(label_idx): float(score)
                        for label_idx, score in enumerate(row_probs.tolist())
                    }
                    yield idx, {
                        "positive_sentiment": int(scores.get("positive", 0.0) >= args.threshold),
                        "negative_sentiment": int(scores.get("negative", 0.0) >= args.threshold),
                        "neutral_sentiment": int(scores.get("neutral", 0.0) >= args.threshold),
                        "sentiment_label": canonical_label(label_id),
                        "positive_sentiment_score": scores.get("positive", 0.0),
                        "negative_sentiment_score": scores.get("negative", 0.0),
                        "neutral_sentiment_score": scores.get("neutral", 0.0),
                    }

    return label_rows


def add_openai_moderation_args(parser: argparse.ArgumentParser) -> None:
    import os

    sys.path.insert(0, str(TOXICITY_ROOT))
    import eval_openai_moderation as base

    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--model", default=base.DEFAULT_MODEL)
    parser.add_argument("--timeout-s", type=int, default=30)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--backoff-base-s", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--rpm", type=int, default=base.DEFAULT_RPM)
    parser.add_argument("--tpm", type=int, default=base.DEFAULT_TPM)
    parser.add_argument("--rpd", type=int, default=base.DEFAULT_RPD)


def label_openai_moderation_features(args: argparse.Namespace, features: Sequence[str]) -> None:
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    sys.path.insert(0, str(TOXICITY_ROOT))
    import eval_openai_moderation as base

    if not args.api_key:
        raise SystemExit("Missing OpenAI API key. Pass --api-key or set OPENAI_API_KEY.")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")

    selected = set(features)
    known = {"sexual", "violence"}
    if not selected <= known:
        raise ValueError(f"Unknown moderation features: {sorted(selected - known)}")

    rate_limiter = base.ApiRateLimiter(rpm=args.rpm, tpm=args.tpm, rpd=args.rpd)

    for source in selected_sources(args):
        if not source.path.exists():
            raise FileNotFoundError(f"Missing input for {source.group}/{source.name}: {source.path}")
        rows = load_text_rows(source, limit=args.limit)
        outputs = {}
        for feature in sorted(selected):
            path = output_path(args.out_dir, source, feature)
            out_rows, remaining = existing_output_or_resume(path, total=len(rows), overwrite=args.overwrite)
            outputs[feature] = {"path": path, "rows": out_rows, "remaining": set(remaining)}

        remaining_indices = sorted(set().union(*(state["remaining"] for state in outputs.values())))
        if remaining_indices:
            progress_files = {
                feature: progress_path(state["path"]).open("a", encoding="utf-8")
                for feature, state in outputs.items()
            }

            def work(idx: int) -> tuple[int, dict[str, dict[str, float | int]]]:
                text = rows[idx].text
                labels = {feature: {feature: 0, f"{feature}_score": 0.0} for feature in selected}
                if not text:
                    return idx, labels
                rate_limiter.acquire(request_tokens=base.estimate_text_tokens(text))
                response = base.moderate_text(
                    text=text,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    model=args.model,
                    timeout_s=args.timeout_s,
                    max_retries=args.max_retries,
                    backoff_base_s=args.backoff_base_s,
                )
                results = response.get("results") if isinstance(response, dict) else []
                first = results[0] if results and isinstance(results[0], dict) else {}
                categories = first.get("categories") if isinstance(first, dict) else {}
                category_scores = first.get("category_scores") if isinstance(first, dict) else {}
                for feature in selected:
                    score = category_scores.get(feature, 0.0) if isinstance(category_scores, dict) else 0.0
                    labels[feature] = {
                        feature: int(bool(categories.get(feature, False))),
                        f"{feature}_score": float(score),
                    }
                return idx, labels

            progress = tqdm(total=len(remaining_indices), desc=source.name, unit="row")
            try:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    indices = iter(remaining_indices)
                    pending = {
                        pool.submit(work, idx)
                        for idx in islice(indices, args.workers)
                    }
                    while pending:
                        done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                        for fut in done:
                            idx, labels = fut.result()
                            for feature, label in labels.items():
                                state = outputs[feature]
                                if idx in state["remaining"]:
                                    out_row = output_row(rows[idx], label)
                                    state["rows"][idx] = out_row
                                    append_progress(progress_files[feature], idx=idx, row=out_row)
                            progress.update(1)
                            next_idx = next(indices, None)
                            if next_idx is not None:
                                pending.add(pool.submit(work, next_idx))
            finally:
                progress.close()
                for handle in progress_files.values():
                    handle.close()

        for feature, state in outputs.items():
            finish_output(state["path"], state["rows"])
            print(f"Wrote {state['path']}")


def load_lexicon(path: Path) -> list[str]:
    words = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            word = line.strip().lower()
            if len(word) > 2:
                words.add(word)
    return sorted(words)


def label_with_lexicon(args: argparse.Namespace) -> Callable[[list[TextRow], list[int]], Iterable[tuple[int, Any]]]:
    words = load_lexicon(args.lexicon)
    if not words:
        raise ValueError(f"No lexicon entries found in {args.lexicon}")
    patterns = [
        re.compile(rf"(?<!\w){re.escape(word)}(?!\w)", flags=re.IGNORECASE)
        for word in words
    ]

    def label_rows(rows: list[TextRow], remaining: list[int]) -> Iterable[tuple[int, Any]]:
        for idx in tqdm(remaining, desc="lexical_hate", unit="row"):
            count = sum(len(pattern.findall(rows[idx].text)) for pattern in patterns)
            yield idx, {"lexical_hate": int(count > 0), "lexical_hate_count": count}

    return label_rows


def add_vllm_classification_args(
    parser: argparse.ArgumentParser,
    *,
    default_hf_model_dir: Path,
    default_served_model_name: str,
    default_port: int = 8000,
    default_batch_size: int = 32,
) -> None:
    parser.add_argument("--hf-model-dir", type=Path, default=default_hf_model_dir)
    parser.add_argument("--served-model-name", default=default_served_model_name)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=default_batch_size)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--server-timeout-seconds", type=float, default=480.0)
    parser.add_argument("--request-timeout-seconds", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-backoff-seconds", type=float, default=2.0)
    parser.add_argument("--skip-server-start", action="store_true")
    parser.add_argument("--keep-server-alive", action="store_true")
    parser.add_argument("--api-key", default=None, help="Optional vLLM API key for both server and client.")
    parser.add_argument("--vllm-log-dir", type=Path, default=TOXICITY_ROOT / "jobs" / "logs")
    parser.add_argument(
        "--vllm-arg",
        action="append",
        default=[],
        help="Extra argument passed to vLLM. Repeat for multiple args, e.g. --vllm-arg=--tensor-parallel-size --vllm-arg=2.",
    )


def visible_gpu_ids() -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw:
        return [value.strip() for value in raw.split(",") if value.strip()]
    slurm_gpus = os.environ.get("SLURM_GPUS_ON_NODE")
    if slurm_gpus and slurm_gpus.isdigit():
        return [str(idx) for idx in range(int(slurm_gpus))]
    return []


def start_vllm_classification_server(args: argparse.Namespace, *, feature: str) -> VllmServer:
    base_url = f"http://{args.host}:{args.port}"
    if args.skip_server_start:
        return VllmServer(
            proc=None,
            log_handle=None,
            host=args.host,
            port=args.port,
            base_url=base_url,
            model_name=args.served_model_name,
        )

    if not args.hf_model_dir.exists():
        raise FileNotFoundError(f"Missing HF model directory for {feature}: {args.hf_model_dir}")

    log_dir = args.vllm_log_dir if args.vllm_log_dir.is_absolute() else Path.cwd() / args.vllm_log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    job_id = os.environ.get("SLURM_JOB_ID", "manual")
    log_path = log_dir / f"vllm_{feature}.{job_id}.port{args.port}.log"
    log_handle = log_path.open("w", encoding="utf-8")
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(args.hf_model_dir),
        "--served-model-name",
        args.served_model_name,
        "--runner",
        "pooling",
        "--convert",
        "classify",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--trust-remote-code",
        *args.vllm_arg,
    ]
    if args.api_key:
        command.extend(["--api-key", args.api_key])

    print(f"Starting vLLM classification server for {feature}: {' '.join(command)}", flush=True)
    print(f"vLLM log: {log_path}", flush=True)
    proc = subprocess.Popen(
        command,
        env=os.environ.copy(),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return VllmServer(
        proc=proc,
        log_handle=log_handle,
        host=args.host,
        port=args.port,
        base_url=base_url,
        model_name=args.served_model_name,
        log_path=log_path,
    )


async def wait_for_vllm_server(server: VllmServer, timeout_seconds: float) -> None:
    import httpx

    deadline = time.monotonic() + timeout_seconds
    health_urls = [f"{server.base_url}/v1/models", f"{server.base_url}/health"]
    async with httpx.AsyncClient(timeout=10.0) as client:
        while time.monotonic() < deadline:
            if server.proc is not None and server.proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM server on port {server.port} exited early with code {server.proc.returncode}. "
                    f"See {server.log_path}"
                )
            for url in health_urls:
                try:
                    response = await client.get(url)
                    if response.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
            await asyncio.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for vLLM server at {server.base_url}. See {server.log_path}")


def stop_vllm_server(server: VllmServer, *, keep_alive: bool) -> None:
    if keep_alive or server.proc is None:
        if server.log_handle is not None:
            server.log_handle.close()
        return
    server.proc.terminate()
    try:
        server.proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        server.proc.kill()
        server.proc.wait()
    if server.log_handle is not None:
        server.log_handle.close()


def _flatten_probs(value: Any) -> list[float]:
    if not isinstance(value, list):
        raise ValueError(f"Expected probability list, got {type(value).__name__}")
    if value and all(isinstance(item, list) for item in value):
        flattened = []
        for item in value:
            if len(item) == 1:
                flattened.append(float(item[0]))
            elif len(item) >= 2:
                flattened.append(float(item[-1]))
        return flattened
    return [float(item) for item in value]


def positive_probs(classify_item: dict[str, Any], label_count: int) -> list[float]:
    raw_probs = classify_item.get("probs", classify_item.get("embedding"))
    probs = _flatten_probs(raw_probs)
    if label_count == 1:
        if len(probs) == 1:
            return [probs[0]]
        if len(probs) >= 2:
            return [probs[-1]]
    if len(probs) == label_count:
        return probs
    if len(probs) == label_count * 2:
        return [probs[idx + 1] for idx in range(0, len(probs), 2)]
    raise ValueError(f"Expected {label_count} probabilities, got {len(probs)}: {probs[:10]}")


def binary_label_from_classify_item(
    classify_item: dict[str, Any],
    *,
    label_names: Sequence[str],
    threshold: float,
    include_identity: bool,
) -> dict[str, float | int]:
    probs = positive_probs(classify_item, len(label_names))
    labels = [int(prob >= threshold) for prob in probs]
    row = {label: int(value) for label, value in zip(label_names, labels)}
    row.update({f"{label}_score": float(prob) for label, prob in zip(label_names, probs)})
    if include_identity:
        row["identity"] = int(any(labels))
        row["identity_score"] = max(probs) if probs else 0.0
    return row


async def classify_batch(
    client: Any,
    server: VllmServer,
    *,
    texts: Sequence[str],
    timeout_seconds: float,
    api_key: str | None,
) -> list[dict[str, Any]]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    response = await client.post(
        f"{server.base_url}/classify",
        headers=headers,
        json={"model": server.model_name, "input": list(texts)},
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data")
    if not isinstance(data, list):
        raise ValueError(f"Unexpected /classify response: {payload}")
    return sorted(data, key=lambda item: int(item.get("index", 0)))


async def classify_batch_with_retries(
    client: Any,
    server: VllmServer,
    *,
    texts: Sequence[str],
    timeout_seconds: float,
    api_key: str | None,
    max_retries: int,
    backoff_seconds: float,
) -> list[dict[str, Any]]:
    import httpx

    for attempt in range(max_retries + 1):
        try:
            return await classify_batch(
                client,
                server,
                texts=texts,
                timeout_seconds=timeout_seconds,
                api_key=api_key,
            )
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            if attempt >= max_retries:
                raise
            wait_s = min(backoff_seconds * (2**attempt), 60.0)
            print(
                f"/classify failed for batch_size={len(texts)} on attempt {attempt + 1}/{max_retries + 1}: "
                f"{type(exc).__name__}; retrying in {wait_s:.1f}s",
                flush=True,
            )
            await asyncio.sleep(wait_s)
    raise RuntimeError("classify retries exhausted")


async def _label_source_with_vllm(
    args: argparse.Namespace,
    server: VllmServer,
    *,
    source: SourceSpec,
    feature: str,
    label_names: Sequence[str],
    include_identity: bool,
) -> None:
    import httpx

    if not source.path.exists():
        raise FileNotFoundError(f"Missing input for {source.group}/{source.name}: {source.path}")
    rows = load_text_rows(source, limit=args.limit)
    out_path = output_path(args.out_dir, source, feature)
    out_rows, remaining = fresh_output_or_resume(out_path, total=len(rows), overwrite=args.overwrite)
    if not remaining:
        finish_output(out_path, out_rows)
        print(f"Wrote {out_path}")
        return

    semaphore = asyncio.Semaphore(args.concurrency)
    progress = tqdm(total=len(remaining), desc=source.name, unit="row")

    async def classify_indices(batch_indices: list[int]) -> list[tuple[int, dict[str, float | int]]]:
        empty = [idx for idx in batch_indices if not rows[idx].text]
        nonempty = [idx for idx in batch_indices if rows[idx].text]
        results: list[tuple[int, dict[str, float | int]]] = []
        if empty:
            zero_item = {"probs": [0.0] * len(label_names)}
            zero_label = binary_label_from_classify_item(
                zero_item,
                label_names=label_names,
                threshold=args.threshold,
                include_identity=include_identity,
            )
            results.extend((idx, zero_label) for idx in empty)
        if nonempty:
            async with semaphore:
                items = await classify_batch_with_retries(
                    client,
                    server,
                    texts=[rows[idx].text for idx in nonempty],
                    timeout_seconds=args.request_timeout_seconds,
                    api_key=args.api_key,
                    max_retries=args.max_retries,
                    backoff_seconds=args.retry_backoff_seconds,
                )
            if len(items) != len(nonempty):
                raise ValueError(f"/classify returned {len(items)} rows for {len(nonempty)} inputs")
            results.extend(
                (
                    idx,
                    binary_label_from_classify_item(
                        item,
                        label_names=label_names,
                        threshold=args.threshold,
                        include_identity=include_identity,
                    ),
                )
                for idx, item in zip(nonempty, items)
            )
        return results

    try:
        with progress_path(out_path).open("a", encoding="utf-8") as progress_f:
            async with httpx.AsyncClient() as client:
                tasks = [asyncio.create_task(classify_indices(batch)) for batch in batched(remaining, args.batch_size)]
                for task in asyncio.as_completed(tasks):
                    for idx, label in await task:
                        row = output_row(rows[idx], label)
                        out_rows[idx] = row
                        append_progress(progress_f, idx=idx, row=row)
                        progress.update(1)
    finally:
        progress.close()

    finish_output(out_path, out_rows)
    print(f"Wrote {out_path}")


async def label_sources_with_vllm_classification_async(
    args: argparse.Namespace,
    *,
    feature: str,
    label_names: Sequence[str],
    include_identity: bool = False,
) -> None:
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1")

    server = start_vllm_classification_server(args, feature=feature)
    try:
        await wait_for_vllm_server(server, args.server_timeout_seconds)
        for source in selected_sources(args):
            await _label_source_with_vllm(
                args,
                server,
                source=source,
                feature=feature,
                label_names=label_names,
                include_identity=include_identity,
            )
    finally:
        stop_vllm_server(server, keep_alive=args.keep_server_alive)


def label_sources_with_vllm_classification(
    args: argparse.Namespace,
    *,
    feature: str,
    label_names: Sequence[str],
    include_identity: bool = False,
) -> None:
    asyncio.run(
        label_sources_with_vllm_classification_async(
            args,
            feature=feature,
            label_names=label_names,
            include_identity=include_identity,
        )
    )
