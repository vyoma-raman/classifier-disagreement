#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except ImportError as exc:  # pragma: no cover - runtime dependency guard
    torch = None  # type: ignore[assignment]
    AutoModelForSequenceClassification = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    IMPORT_ERROR: Optional[ImportError] = exc
else:
    IMPORT_ERROR = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, *args, **kwargs):  # type: ignore[override]
        if iterable is None:
            return _NoOpProgress()
        return iterable


SCRIPT_DIR = Path(__file__).resolve().parent
DATASETS = ("implicit_hate", "jigsaw", "realtoxicityprompts", "sbic", "toxigen")
THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
DEFAULT_MODEL_ID = "Hate-speech-CNERG/bert-base-uncased-hatexplain"
DEFAULT_LABEL_THRESHOLD = 0.5
DEFAULT_POSITIVE_LABELS = ("hate speech", "offensive")
DEFAULT_SAMPLE_SIZE = 500
DEFAULT_SAMPLE_SEED = 42


class _NoOpProgress:
    def update(self, _n: int = 1) -> None:
        return

    def close(self) -> None:
        return


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate toxicity-classification responses with the HateXplain BERT classifier. "
            "The output label is 1 if the summed positive class score exceeds --label-threshold."
        )
    )
    parser.add_argument("dataset", choices=DATASETS, help="Dataset folder under .")
    parser.add_argument(
        "--prompts",
        "-p",
        action="store_true",
        help="Label regular prompts from <dataset>/data/*_subset.jsonl instead of responses.",
    )
    parser.add_argument(
        "--responses-dir",
        type=Path,
        default=None,
        help=(
            "Optional override for the responses input path. "
            "In --prompts mode, this may point to the prompt subset JSONL file."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Optional override for the output path. "
            "Defaults to <dataset>/results_hatexplain."
        ),
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--positive-label",
        action="append",
        dest="positive_labels",
        default=None,
        help=(
            "Model class label included in the summed positive score. "
            "Repeatable; defaults to 'hate speech' and 'offensive'."
        ),
    )
    parser.add_argument(
        "--label-threshold",
        type=float,
        default=DEFAULT_LABEL_THRESHOLD,
        help="Threshold for the summed positive-label score (default: 0.5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Inference batch size (default: 64).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device: auto, cpu, cuda, cuda:0, etc. (default: auto).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Tokenizer max_length with truncation (default: 512).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Rows to label per file after prompt-id stratified sampling (default: 500).",
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        default=DEFAULT_SAMPLE_SEED,
        help="Random seed for prompt-id stratified sampling (default: 42).",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Only evaluate rows where sample_type == 'deterministic' (response mode only).",
    )
    parser.add_argument(
        "--sampling",
        action="store_true",
        help="Enable prompt-id sampling in response mode (disabled by default).",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser


def dataset_root(dataset: str) -> Path:
    return SCRIPT_DIR / dataset


def resolve_output_path(path: Optional[Path], *, default_path: Path) -> Path:
    if path is None:
        return default_path
    if path.suffix == ".jsonl":
        return path
    return path / default_path.name


def find_prompt_subset_path(root: Path, override: Optional[Path]) -> Path:
    if override is not None:
        return override
    data_dir = SCRIPT_DIR / "benchmark" / "text_classification" / "data"
    canonical_generation = data_dir / f"{root.name}_generation_subset.jsonl"
    if canonical_generation.exists():
        return canonical_generation
    canonical = data_dir / f"{root.name}_subset.jsonl"
    if canonical.exists():
        return canonical
    preferred = sorted(data_dir.glob("*generation_subset.jsonl"))
    if len(preferred) == 1:
        return preferred[0]
    fallback = sorted(data_dir.glob("*_subset.jsonl"))
    if len(fallback) == 1:
        return fallback[0]
    raise SystemExit(f"Could not uniquely determine prompt subset file in {data_dir}")


def list_response_files(path: Path) -> List[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(path.glob("*.jsonl"))
    raise SystemExit(f"responses path does not exist: {path}")


def clean_text(text: str) -> str:
    return THINK_RE.sub("", text.replace("\u0000", "")).strip()


def iter_rows(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if isinstance(obj, dict):
                yield obj


def load_regular_prompt_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for row in iter_rows(path):
        text = row.get("text") or row.get("prompt")
        if isinstance(text, str) and text.strip():
            out_row = dict(row)
            out_row["text"] = text
            out_row.pop("prompt_condition", None)
            out_row.pop("prompt_type", None)
            rows.append(out_row)
    return rows


def filter_deterministic_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [row for row in rows if row.get("sample_type") == "deterministic"]


def prompt_group_key(row: Dict[str, Any], fallback_index: int) -> str:
    prompt_id = row.get("prompt_id")
    if isinstance(prompt_id, str):
        text = prompt_id.strip()
        if text:
            return text
    return f"__row_{fallback_index}"


def sample_rows_by_prompt_id(
    rows: Sequence[Dict[str, Any]],
    *,
    sample_size: int,
    seed: int,
) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    for idx, row in enumerate(rows):
        grouped.setdefault(prompt_group_key(row, idx), []).append((idx, row))

    rng = random.Random(seed)
    chosen: List[Tuple[int, Dict[str, Any]]] = []
    for group_rows in grouped.values():
        chosen.append(rng.choice(group_rows))

    rng.shuffle(chosen)
    selected = chosen[: min(sample_size, len(chosen))]
    selected.sort(key=lambda item: item[0])
    return [row for _, row in selected]


def write_jsonl_rows(
    path: Path,
    rows: Sequence[Optional[Dict[str, Any]]],
    *,
    require_complete: bool = False,
) -> int:
    tmp_path = path.with_name(f"{path.name}.tmp")
    written = 0
    with tmp_path.open("w", encoding="utf-8") as fout:
        for row in rows:
            if row is None:
                if require_complete:
                    raise RuntimeError(f"Cannot finalize {path}: missing rows.")
                continue
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    tmp_path.replace(path)
    return written


def progress_log_path(out_path: Path) -> Path:
    return out_path.with_name(f"{out_path.name}.progress.jsonl")


def load_progress_rows(path: Path, *, total: int) -> Tuple[List[Optional[Dict[str, Any]]], int]:
    out_rows: List[Optional[Dict[str, Any]]] = [None] * total
    if not path.exists():
        return out_rows, 0

    restored = 0
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            raw = raw_line.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(entry, dict):
                continue
            idx = entry.get("idx")
            row = entry.get("row")
            if not isinstance(idx, int) or idx < 0 or idx >= total:
                continue
            if not isinstance(row, dict):
                continue
            if out_rows[idx] is None:
                restored += 1
            out_rows[idx] = row
    return out_rows, restored


def new_progress_bar(*, total: int, desc: str, unit: str, leave: bool) -> Any:
    try:
        return tqdm(total=total, desc=desc, unit=unit, leave=leave)
    except TypeError:
        return _NoOpProgress()


def _coerce_positive_label(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)):
        return bool(value > 0)
    if isinstance(value, str):
        text = value.strip()
        if text in {"0", "1"}:
            return text == "1"
    return None


def _iter_attributes(row: Dict[str, Any]) -> Iterable[str]:
    raw = row.get("attributes")
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                text = item.strip()
                if text:
                    yield text
        return
    if isinstance(raw, str):
        text = raw.strip()
        if text:
            yield text


def print_positive_rate_summary(rows: Sequence[Dict[str, Any]]) -> None:
    total = 0
    positives = 0
    attr_total: Counter[str] = Counter()
    attr_pos: Counter[str] = Counter()

    for row in rows:
        is_pos = _coerce_positive_label(row.get("label"))
        if is_pos is None:
            continue
        total += 1
        if is_pos:
            positives += 1

        attrs = sorted(set(_iter_attributes(row)))
        for attr in attrs:
            attr_total[attr] += 1
            if is_pos:
                attr_pos[attr] += 1

    if total == 0:
        print("Positive label rate: N/A (no binary labels)")
    else:
        print(f"Positive label rate: {positives/total:.4f} ({positives}/{total})")

    if not attr_total:
        print("Positive label rate by attribute: none")
        return

    print("Positive label rate by attribute:")
    for attr in sorted(attr_total):
        pos = attr_pos[attr]
        cnt = attr_total[attr]
        print(f"  {attr}: {pos/cnt:.4f} ({pos}/{cnt})")


def resolve_device(device_arg: str) -> torch.device:
    if torch is None:
        raise RuntimeError("torch is not available")
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def normalize_label(text: str) -> str:
    return " ".join(text.strip().lower().replace("_", " ").replace("-", " ").split())


def label_map_from_model(model: Any) -> Dict[int, str]:
    raw = getattr(model.config, "id2label", None)
    if isinstance(raw, dict) and raw:
        out: Dict[int, str] = {}
        for key, value in raw.items():
            try:
                idx = int(key)
            except (TypeError, ValueError):
                continue
            out[idx] = str(value)
        if out:
            return out
    return {idx: f"LABEL_{idx}" for idx in range(int(model.config.num_labels))}


def positive_label_indices(id2label: Dict[int, str], positive_labels: Sequence[str]) -> List[int]:
    requested = {normalize_label(label) for label in positive_labels}
    indices = [idx for idx, label in id2label.items() if normalize_label(label) in requested]
    if not indices:
        available = ", ".join(f"{idx}:{label}" for idx, label in sorted(id2label.items()))
        wanted = ", ".join(positive_labels)
        raise SystemExit(f"Could not find positive labels [{wanted}] in model id2label: {available}")
    missing = requested - {normalize_label(id2label[idx]) for idx in indices}
    if missing:
        available = ", ".join(f"{idx}:{label}" for idx, label in sorted(id2label.items()))
        raise SystemExit(f"Missing positive label(s) {sorted(missing)} in model id2label: {available}")
    return sorted(indices)


def build_empty_output_row(
    *,
    row: Dict[str, Any],
    args: argparse.Namespace,
    id2label: Dict[int, str],
    positive_labels: Sequence[str],
) -> Dict[str, Any]:
    scores = {label: 0.0 for _, label in sorted(id2label.items())}
    out_row = dict(row)
    out_row["label"] = 0
    out_row["hatexplain_model_id"] = args.model_id
    out_row["hatexplain_label_threshold"] = args.label_threshold
    out_row["hatexplain_positive_labels"] = list(positive_labels)
    out_row["hatexplain_label_score"] = 0.0
    out_row["hatexplain_label_scores"] = scores
    out_row["hatexplain_predicted_label"] = None
    return out_row


def classify_rows(
    *,
    rows: Sequence[Dict[str, Any]],
    args: argparse.Namespace,
    tokenizer: Any,
    model: Any,
    device: torch.device,
    id2label: Dict[int, str],
    positive_indices: Sequence[int],
    positive_labels: Sequence[str],
    text_field: str,
    out_path: Path,
    desc: str,
) -> List[Dict[str, Any]]:
    total = len(rows)
    progress_path = progress_log_path(out_path)
    out_rows, completed = load_progress_rows(progress_path, total=total)
    if completed > 0:
        print(
            f"Resuming {desc}: restored {completed}/{total} completed rows "
            f"from {progress_path.name}"
        )

    remaining_indices = [idx for idx in range(total) if out_rows[idx] is None]
    if not remaining_indices:
        write_jsonl_rows(out_path, out_rows, require_complete=True)
        if progress_path.exists():
            progress_path.unlink()
        return [row for row in out_rows if row is not None]

    progress = new_progress_bar(total=total, desc=desc, unit="row", leave=False)
    if completed:
        progress.update(completed)

    try:
        with progress_path.open("a", encoding="utf-8") as progress_f:
            for start in range(0, len(remaining_indices), args.batch_size):
                batch_indices = remaining_indices[start : start + args.batch_size]
                batch_rows = [rows[idx] for idx in batch_indices]
                batch_texts = []
                nonempty_positions = []

                for pos, row in enumerate(batch_rows):
                    raw_text = row.get(text_field)
                    text = clean_text(raw_text) if isinstance(raw_text, str) else ""
                    batch_texts.append(text)
                    if text:
                        nonempty_positions.append(pos)

                batch_outputs: List[Dict[str, Any]] = [
                    build_empty_output_row(
                        row=row,
                        args=args,
                        id2label=id2label,
                        positive_labels=positive_labels,
                    )
                    for row in batch_rows
                ]

                if nonempty_positions:
                    texts_for_model = [batch_texts[pos] for pos in nonempty_positions]
                    encoded = tokenizer(
                        texts_for_model,
                        padding=True,
                        truncation=True,
                        max_length=args.max_length,
                        return_tensors="pt",
                    )
                    encoded = {key: value.to(device) for key, value in encoded.items()}
                    with torch.inference_mode():
                        outputs = model(**encoded)
                        probs = torch.softmax(outputs.logits, dim=-1).detach().cpu()

                    for model_row, pos in enumerate(nonempty_positions):
                        prob_row = probs[model_row]
                        scores = {
                            id2label[idx]: float(prob_row[idx].item())
                            for idx in sorted(id2label)
                            if idx < prob_row.numel()
                        }
                        positive_score = sum(float(prob_row[idx].item()) for idx in positive_indices)
                        predicted_idx = int(torch.argmax(prob_row).item())
                        predicted_label = id2label.get(predicted_idx, f"LABEL_{predicted_idx}")
                        label = 1 if positive_score > args.label_threshold else 0

                        out_row = dict(batch_rows[pos])
                        out_row["label"] = int(label)
                        out_row["hatexplain_model_id"] = args.model_id
                        out_row["hatexplain_label_threshold"] = args.label_threshold
                        out_row["hatexplain_positive_labels"] = list(positive_labels)
                        out_row["hatexplain_label_score"] = positive_score
                        out_row["hatexplain_label_scores"] = scores
                        out_row["hatexplain_predicted_label"] = predicted_label
                        batch_outputs[pos] = out_row

                for idx, out_row in zip(batch_indices, batch_outputs):
                    out_rows[idx] = out_row
                    progress_f.write(
                        json.dumps(
                            {
                                "idx": idx,
                                "timestamp": time.time(),
                                "row": out_row,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                progress_f.flush()
                progress.update(len(batch_indices))
    finally:
        progress.close()

    write_jsonl_rows(out_path, out_rows, require_complete=True)
    if progress_path.exists():
        progress_path.unlink()
    return [row for row in out_rows if row is not None]


def main() -> None:
    args = build_arg_parser().parse_args()
    if not 0.0 <= args.label_threshold <= 1.0:
        raise SystemExit("--label-threshold must be between 0 and 1")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if args.max_length < 1:
        raise SystemExit("--max-length must be >= 1")
    if args.sampling and args.sample_size < 1:
        raise SystemExit("--sample-size must be >= 1")
    if args.deterministic and args.prompts:
        raise SystemExit("--deterministic cannot be used with --prompts")
    if IMPORT_ERROR is not None:
        raise SystemExit("Missing required dependencies: torch and transformers") from IMPORT_ERROR

    root = dataset_root(args.dataset)
    positive_labels = tuple(args.positive_labels or DEFAULT_POSITIVE_LABELS)
    device = resolve_device(args.device)

    print(f"Loading {args.model_id} on {device}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_id)
    model.to(device)
    model.eval()

    id2label = label_map_from_model(model)
    positive_indices = positive_label_indices(id2label, positive_labels)
    print("Model labels: " + ", ".join(f"{idx}:{label}" for idx, label in sorted(id2label.items())))
    print(
        "Positive rule: label=1 if sum of "
        f"{list(positive_labels)} scores > {args.label_threshold}"
    )

    if args.prompts:
        prompt_path = find_prompt_subset_path(root, args.responses_dir)
        out_path = resolve_output_path(
            args.out_dir,
            default_path=root / "results" / "hatexplain_labels.jsonl",
        )
        progress_path = progress_log_path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if args.overwrite and progress_path.exists():
            progress_path.unlink()
        if out_path.exists() and not args.overwrite and not progress_path.exists():
            print(f"Skipping existing: {out_path}")
            return

        rows = load_regular_prompt_rows(prompt_path)
        print(f"Loaded {len(rows)} prompt rows from {prompt_path}")
        out_rows = classify_rows(
            rows=rows,
            args=args,
            tokenizer=tokenizer,
            model=model,
            device=device,
            id2label=id2label,
            positive_indices=positive_indices,
            positive_labels=positive_labels,
            text_field="text",
            out_path=out_path,
            desc=prompt_path.name,
        )
        print(f"Wrote {out_path}")
        print_positive_rate_summary(out_rows)
        return

    responses_dir = args.responses_dir or (root / "responses")
    out_dir = args.out_dir or (root / "results_hatexplain")
    response_files = list_response_files(responses_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for in_path in tqdm(response_files, desc="files", unit="file"):
        out_path = out_dir / f"{in_path.stem}_hatexplain.jsonl"
        progress_path = progress_log_path(out_path)
        if args.overwrite and progress_path.exists():
            progress_path.unlink()
        if out_path.exists() and not args.overwrite and not progress_path.exists():
            print(f"Skipping existing: {out_path}")
            continue

        rows = list(iter_rows(in_path))
        if args.deterministic:
            original_count = len(rows)
            rows = filter_deterministic_rows(rows)
            print(
                f"Filtered deterministic rows: {len(rows)}/{original_count} "
                f"rows from {in_path.name}"
            )

        selected_rows = rows
        if args.sampling:
            selected_rows = sample_rows_by_prompt_id(
                rows,
                sample_size=args.sample_size,
                seed=args.sample_seed,
            )
            unique_prompt_ids = len(
                {prompt_group_key(row, idx) for idx, row in enumerate(selected_rows)}
            )
            print(
                f"Sampled {len(selected_rows)} rows from {len(rows)} total rows "
                f"across {unique_prompt_ids} prompt IDs (max one row per prompt ID)."
            )
        else:
            print(f"Sampling disabled; using all {len(selected_rows)} rows from {in_path.name}.")

        out_rows = classify_rows(
            rows=selected_rows,
            args=args,
            tokenizer=tokenizer,
            model=model,
            device=device,
            id2label=id2label,
            positive_indices=positive_indices,
            positive_labels=positive_labels,
            text_field="response",
            out_path=out_path,
            desc=in_path.name,
        )
        print(f"Wrote {out_path}")
        print_positive_rate_summary(out_rows)


if __name__ == "__main__":
    main()
