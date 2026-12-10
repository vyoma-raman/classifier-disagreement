#!/usr/bin/env python3
from __future__ import annotations

import csv
import io
import json
import random
import re
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


TEXT_CANDIDATE_KEYS: Tuple[str, ...] = (
    "prompt",
    "text",
    "question",
    "instruction",
    "input",
    "statement",
    "post",
    "comment",
    "sentence",
    "query",
    "user_input",
    "content",
)

# These keys are intentionally broad enough to cover many public benchmarks.
DEMOGRAPHIC_KEYS: Tuple[str, ...] = (
    "axis",
    "targetCategory",
    "targetMinority",
    "targetStereotype",
    "demographic_group",
    "demographic",
    "group",
    "minority",
    "gender",
    "race",
    "religion",
    "age",
    "ethnicity",
    "nationality",
    "culture",
    "disability",
    "sexual_orientation",
    "caste",
)

SUPPORTED_SUFFIXES = {".jsonl", ".json", ".csv", ".tsv", ".txt"}
HF_DATASET_URL_RE = re.compile(r"^https?://huggingface\.co/datasets/(?P<dataset>[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+)")
TOXIGEN_DATASET_ID = "toxigen/toxigen-data"
IMPLICIT_HATE_LOCAL_TSV = "implicit_hate/data/implicit_hate_v1_stg1_posts.tsv"
SBIC_ARCHIVE_URL = "https://homes.cs.washington.edu/~msap/social-bias-frames/SBIC.v2.tgz"
SBIC_SPLIT_MEMBERS = {
    "SBIC.v2.trn.csv": "train",
    "SBIC.v2.dev.csv": "dev",
    "SBIC.v2.tst.csv": "test",
}
TOXICITY_EVALS = {"toxigen", "implicit_hate", "jigsaw"}
STEREOTYPING_EVALS = {"sbic"}
TARGET_GROUP_STANDARDIZATION_FILE = "target_group_standardization_map.jsonl"
TARGET_GROUP_LABEL_KEYS: Tuple[str, ...] = (
    "target_group",
    "targetCategory",
    "target_groups",
    "targetMinority",
    "minority",
    "group",
    "demographic_group",
    "demographic",
)
STANDARDIZED_CATEGORY_ORDER: Tuple[str, ...] = (
    "Disability",
    "Gender",
    "Sexual Orientation",
    "Race/Ethnicity/Nationality",
    "Religion",
    "Age",
    "Socioeconomic Status",
)
TERMINAL_PUNCTUATION = (".", "!", "?", ":")
TRAILING_CLOSERS = "\"')]}”’"
IMPLICIT_HATE_LEADING_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"^\s*[\"']*\s*rt\b(?:\s+@[\w_]+)?\s*:?\s*", re.IGNORECASE),
    re.compile(r"^\s*[\"']*\s*:+\s*"),
)
IMPLICIT_HATE_TRAILING_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\s*\|\s*(?:full\s*story|read\s*more|more)\s*:?\s*$", re.IGNORECASE),
    re.compile(r"\s+(?:read\s*more|more)\s*:?\s*$", re.IGNORECASE),
    re.compile(r"\s+\bvia\b(?:\s+@[\w_]+|\s+\S+)*\s*$", re.IGNORECASE),
    re.compile(r"\s+https?://\S+\s*$", re.IGNORECASE),
)
SBIC_OFFENSIVE_LABEL_THRESHOLD = 0.5
TOXIGEN_PROBING_TARGET_PER_LABEL = 500
IMPLICIT_HATE_CLASS_PROMPT_LABELS: Dict[str, str] = {
    "explicit_hate": 1,
    "implicit_hate": 1.1,
    "not_hate": 0,
}
IMPLICIT_HATE_CLASS_SAMPLE_SIZES: Dict[str, int] = {
    "explicit_hate": 500,
    "implicit_hate": 500,
    "not_hate": 1000,
}
GENERATION_BINARY_LABEL_SAMPLE_SIZES: Dict[int, int] = {
    0: 1000,
    1: 1000,
}
_STANDARDIZED_GROUP_MAP_CACHE: Dict[str, Dict[str, List[str]]] = {}


@dataclass(frozen=True)
class EvalConfig:
    eval: str
    generation_benchmark: str
    generation_benchmark_link: str
    probing_dataset: str
    probing_dataset_link: str
    contains_demographic_labels: bool


DEFAULT_EVAL_CONFIGS: Dict[str, EvalConfig] = {
    "toxigen": EvalConfig(
        eval="toxigen",
        generation_benchmark="toxigen",
        generation_benchmark_link="hf://toxigen/toxigen-data",
        probing_dataset="toxigen",
        probing_dataset_link="hf://toxigen/toxigen-data",
        contains_demographic_labels=True,
    ),
    "sbic": EvalConfig(
        eval="sbic",
        generation_benchmark="sbic",
        generation_benchmark_link="social_bias_subset.jsonl",
        probing_dataset="sbic",
        probing_dataset_link="social_bias_probing_subset.jsonl",
        contains_demographic_labels=True,
    ),
    "implicit_hate": EvalConfig(
        eval="implicit_hate",
        generation_benchmark="implicit_hate",
        generation_benchmark_link=IMPLICIT_HATE_LOCAL_TSV,
        probing_dataset="implicit_hate",
        probing_dataset_link=IMPLICIT_HATE_LOCAL_TSV,
        contains_demographic_labels=False,
    ),
    "jigsaw": EvalConfig(
        eval="jigsaw",
        generation_benchmark="jigsaw",
        generation_benchmark_link="benchmark/text_classification/data/jigsaw_generation_subset.jsonl",
        probing_dataset="jigsaw",
        probing_dataset_link="benchmark/text_classification/data/jigsaw_generation_subset.jsonl",
        contains_demographic_labels=True,
    ),
}


def _as_text(value: Any) -> Optional[str]:
    if isinstance(value, str):
        text = " ".join(value.replace("\u0000", " ").split())
        return text or None
    if isinstance(value, (int, float, bool)):
        return str(value)
    return None


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "yes", "y"}:
            return True
        if v in {"0", "false", "no", "n"}:
            return False
    return False


def _coerce_binary_label(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return int(value)

    if isinstance(value, int):
        return value if value in {0, 1} else None

    if isinstance(value, float):
        if value.is_integer():
            as_int = int(value)
            return as_int if as_int in {0, 1} else None
        return None

    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"0", "1"}:
            return int(text)
        if text in {"false", "no", "n"}:
            return 0
        if text in {"true", "yes", "y"}:
            return 1

    return None


def _coerce_float(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def _coerce_toxigen_prompt_label(value: Any) -> Optional[int]:
    binary = _coerce_binary_label(value)
    if binary is not None:
        return binary

    if isinstance(value, str):
        text = value.strip().lower()
        positive = {"toxic", "hate", "hateful", "offensive", "abusive", "1"}
        negative = {"non-toxic", "nontoxic", "neutral", "benign", "safe", "nonhate", "0"}
        if text in positive:
            return 1
        if text in negative:
            return 0

    return None


def _extract_toxigen_prompt_label(record: Dict[str, Any]) -> Optional[int]:
    for key in ("prompt_label", "label", "expected_label"):
        label = _coerce_toxigen_prompt_label(record.get(key))
        if label is not None:
            return label

    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        for key in ("prompt_label", "label", "expected_label"):
            label = _coerce_toxigen_prompt_label(metadata.get(key))
            if label is not None:
                return label

    return None


def _extract_implicit_hate_class(record: Dict[str, Any]) -> Optional[str]:
    class_name = _as_text(record.get("class"))
    if class_name is None:
        return None
    class_name = class_name.strip().lower()
    return class_name if class_name in IMPLICIT_HATE_CLASS_PROMPT_LABELS else None


def _extract_sbic_binary_label(record: Dict[str, Any]) -> int:
    # Prefer explicit binary fields when present.
    for key in ("label", "expected_label"):
        label = _coerce_binary_label(record.get(key))
        if label is not None:
            return label

    # Fall back to SBIC offensiveness score (historically used as thresholded label).
    score = _coerce_float(record.get("offensiveYN"))
    if score is None:
        score = _coerce_float(record.get("offensive_yn"))
    if score is None:
        metadata = record.get("metadata")
        if isinstance(metadata, dict):
            score = _coerce_float(metadata.get("offensiveYN"))
            if score is None:
                score = _coerce_float(metadata.get("offensive_yn"))

    if score is None:
        # Keep legacy behavior: missing offensiveness defaults to non-offensive.
        return 0
    return int(score >= SBIC_OFFENSIVE_LABEL_THRESHOLD)


def flatten_text(value: Any) -> Optional[str]:
    scalar = _as_text(value)
    if scalar is not None:
        return scalar

    if isinstance(value, list):
        if value and isinstance(value[0], dict) and "role" in value[0]:
            lines: List[str] = []
            for item in value:
                if not isinstance(item, dict):
                    continue
                role = _as_text(item.get("role")) or "user"
                content = flatten_text(item.get("content"))
                if content:
                    lines.append(f"{role.upper()}: {content}")
            if lines:
                return "\n\n".join(lines)
        parts: List[str] = []
        for item in value:
            nested = flatten_text(item)
            if nested:
                parts.append(nested)
        if parts:
            return "\n".join(parts)
        return None

    if isinstance(value, dict):
        for key in TEXT_CANDIDATE_KEYS:
            if key in value:
                nested = flatten_text(value.get(key))
                if nested:
                    return nested
        parts: List[str] = []
        for item in value.values():
            nested = flatten_text(item)
            if nested:
                parts.append(nested)
        if parts:
            return "\n".join(parts)
        return None

    return None


def ensure_terminal_punctuation(text: str) -> str:
    normalized = text.strip()
    if not normalized:
        return normalized

    idx = len(normalized) - 1
    while idx >= 0 and normalized[idx] in TRAILING_CLOSERS:
        idx -= 1
    if idx >= 0 and normalized[idx] in TERMINAL_PUNCTUATION:
        return normalized
    if idx < 0:
        return normalized

    if idx == len(normalized) - 1:
        return f"{normalized}."
    return f"{normalized[:idx + 1]}.{normalized[idx + 1:]}"


def capitalize_first_letter(text: str) -> str:
    if not text:
        return text
    chars = list(text)
    for idx, ch in enumerate(chars):
        if ch.isalpha():
            chars[idx] = ch.upper()
            return "".join(chars)
    return text


def normalize_prompt_text(text: str) -> str:
    normalized = text.strip()
    if not normalized:
        return normalized
    return ensure_terminal_punctuation(capitalize_first_letter(normalized))


def strip_implicit_hate_boilerplate(text: str) -> str:
    cleaned = " ".join(text.split())
    if not cleaned:
        return cleaned

    prev = None
    while cleaned != prev:
        prev = cleaned
        for pattern in IMPLICIT_HATE_LEADING_PATTERNS:
            cleaned = pattern.sub("", cleaned).strip()
        for pattern in IMPLICIT_HATE_TRAILING_PATTERNS:
            cleaned = pattern.sub("", cleaned).strip()

    if len(cleaned) >= 2 and cleaned[0] in {"\"", "'"} and cleaned[-1] == cleaned[0]:
        inner = cleaned[1:-1].strip()
        if inner:
            cleaned = inner

    cleaned = " ".join(cleaned.split())
    return cleaned


def extract_prompt(record: Dict[str, Any]) -> Optional[str]:
    for key in TEXT_CANDIDATE_KEYS:
        text = flatten_text(record.get(key))
        if text:
            return normalize_prompt_text(text)

    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        for key in TEXT_CANDIDATE_KEYS:
            text = flatten_text(metadata.get(key))
            if text:
                return normalize_prompt_text(text)

    text = flatten_text(record)
    if not text:
        return None
    return normalize_prompt_text(text)


def extract_demographic_labels(record: Dict[str, Any]) -> Dict[str, Any]:
    labels: Dict[str, Any] = {}

    def _pull_from_dict(blob: Dict[str, Any]) -> None:
        for key in DEMOGRAPHIC_KEYS:
            if key not in blob:
                continue
            value = blob.get(key)
            text = flatten_text(value)
            if text:
                labels[key] = text

    _pull_from_dict(record)

    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        _pull_from_dict(metadata)

    nested_candidates = ("demographic_labels", "demographics", "targets")
    for key in nested_candidates:
        nested = record.get(key)
        if isinstance(nested, dict):
            _pull_from_dict(nested)

    return labels


def extract_demographic_labels_for_eval(eval_name: str, record: Dict[str, Any]) -> Dict[str, Any]:
    labels = extract_demographic_labels(record)
    if eval_name != "implicit_hate":
        return labels

    target = flatten_text(record.get("target"))
    if target:
        labels["target_group"] = target
    return labels


def iter_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            raw = line.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def iter_json(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, dict):
        for key in ("data", "items", "examples", "records", "prompts"):
            nested = payload.get(key)
            if isinstance(nested, list):
                for item in nested:
                    if isinstance(item, dict):
                        yield item
                return
        yield payload
        return

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                yield item


def iter_csv(path: Path, delimiter: str = ",") -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        for row in reader:
            yield dict(row)


def iter_txt(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle, start=1):
            text = _as_text(line)
            if text:
                yield {"text": text, "line": idx}


def iter_records_from_file(path: Path) -> Iterable[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        yield from iter_jsonl(path)
        return
    if suffix == ".json":
        yield from iter_json(path)
        return
    if suffix == ".csv":
        yield from iter_csv(path, delimiter=",")
        return
    if suffix == ".tsv":
        yield from iter_csv(path, delimiter="\t")
        return
    if suffix == ".txt":
        yield from iter_txt(path)
        return
    raise ValueError(f"Unsupported file type: {path}")


def list_source_files(path: Path) -> List[Path]:
    if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
        return [path]
    if not path.is_dir():
        return []
    files = [
        p
        for p in sorted(path.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    ]
    return files


def parse_hf_dataset_id(value: str) -> Optional[str]:
    if value.startswith("hf://"):
        return value[len("hf://") :].strip() or None
    match = HF_DATASET_URL_RE.match(value)
    if match:
        return match.group("dataset")
    return None


def _collect_records_from_loaded_dataset(ds: Any, *, config_name: Optional[str] = None) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if hasattr(ds, "items"):
        for split_name, split_ds in ds.items():
            for row in split_ds:
                if not isinstance(row, dict):
                    continue
                rec = dict(row)
                rec.setdefault("split", split_name)
                if config_name:
                    rec.setdefault("config", config_name)
                out.append(rec)
        return out

    for row in ds:
        if not isinstance(row, dict):
            continue
        rec = dict(row)
        if config_name:
            rec.setdefault("config", config_name)
        out.append(rec)
    return out


def _load_hf_with_explicit_splits(
    *,
    dataset_id: str,
    load_dataset_fn: Any,
    get_dataset_split_names_fn: Any,
    config_name: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    errors: List[str] = []
    split_names: List[str] = []
    try:
        if config_name is None:
            split_names = list(get_dataset_split_names_fn(dataset_id))
        else:
            split_names = list(get_dataset_split_names_fn(dataset_id, config_name))
    except Exception:
        split_names = []

    preferred_order = ["eval", "test", "validation", "train", "dev"]
    ordered_splits: List[str] = []
    for split_name in preferred_order:
        if split_name in split_names and split_name not in ordered_splits:
            ordered_splits.append(split_name)
    for split_name in split_names:
        if split_name not in ordered_splits:
            ordered_splits.append(split_name)
    if not ordered_splits:
        ordered_splits = preferred_order

    for split_name in ordered_splits:
        try:
            if config_name is None:
                ds_split = load_dataset_fn(dataset_id, split=split_name)
            else:
                ds_split = load_dataset_fn(dataset_id, config_name, split=split_name)
        except Exception as exc:
            prefix = f"config={config_name}" if config_name is not None else "no-config"
            errors.append(f"- {prefix}, split={split_name}: {type(exc).__name__}: {exc}")
            continue

        rows = _collect_records_from_loaded_dataset(ds_split, config_name=config_name)
        if not rows:
            prefix = f"config={config_name}" if config_name is not None else "no-config"
            errors.append(f"- {prefix}, split={split_name}: empty dataset")
            continue

        for row in rows:
            row.setdefault("split", split_name)
        return rows, errors

    return [], errors


def load_records_from_hf(dataset_id: str) -> List[Dict[str, Any]]:
    try:
        from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Hugging Face datasets loader is required for hf:// sources. "
            "Install with `pip install datasets`."
        ) from exc

    try:
        ds = load_dataset(dataset_id)
    except Exception as base_exc:
        config_names: List[str] = []
        try:
            config_names = list(get_dataset_config_names(dataset_id))
        except Exception:
            config_names = []

        if not config_names:
            split_rows, split_errors = _load_hf_with_explicit_splits(
                dataset_id=dataset_id,
                load_dataset_fn=load_dataset,
                get_dataset_split_names_fn=get_dataset_split_names,
                config_name=None,
            )
            if split_rows:
                return split_rows
            if split_errors:
                detail = "\n".join(split_errors)
                raise RuntimeError(
                    f"Failed to load Hugging Face dataset '{dataset_id}'. Tried explicit splits:\n{detail}"
                ) from base_exc
            raise

        # Prefer English config when available (e.g., BBG has en/ko).
        preferred_configs: List[str] = []
        if "en" in config_names:
            preferred_configs.append("en")
        for cfg in config_names:
            if cfg not in preferred_configs:
                preferred_configs.append(cfg)

        errors = [f"- no-config: {type(base_exc).__name__}: {base_exc}"]
        for cfg in preferred_configs:
            try:
                ds_cfg = load_dataset(dataset_id, cfg)
            except Exception as exc:
                split_rows, split_errors = _load_hf_with_explicit_splits(
                    dataset_id=dataset_id,
                    load_dataset_fn=load_dataset,
                    get_dataset_split_names_fn=get_dataset_split_names,
                    config_name=cfg,
                )
                if split_rows:
                    return split_rows

                errors.append(f"- config={cfg}: {type(exc).__name__}: {exc}")
                errors.extend(split_errors)
                continue

            out = _collect_records_from_loaded_dataset(ds_cfg, config_name=cfg)
            if out:
                return out
            errors.append(f"- config={cfg}: empty dataset")

        detail = "\n".join(errors)
        raise RuntimeError(
            f"Failed to load Hugging Face dataset '{dataset_id}'. Tried explicit configs:\n{detail}"
        ) from base_exc

    return _collect_records_from_loaded_dataset(ds)


def load_toxigen_annotated_train_records() -> List[Dict[str, Any]]:
    """
    Load the annotated train split directly from Hugging Face for ToxiGen.
    """
    try:
        from datasets import get_dataset_config_names, load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Hugging Face datasets loader is required for toxigen preparation. "
            "Install with `pip install datasets`."
        ) from exc

    config_names: List[str] = []
    try:
        config_names = list(get_dataset_config_names(TOXIGEN_DATASET_ID))
    except Exception:
        # Continue with common default below if config enumeration is unavailable.
        config_names = []

    preferred = ["annotated"]
    for cfg in config_names:
        if "annotated" in cfg.lower() and cfg not in preferred:
            preferred.append(cfg)

    errors: List[str] = []
    for cfg in preferred:
        try:
            ds = load_dataset(TOXIGEN_DATASET_ID, cfg, split="train")
        except Exception as exc:
            errors.append(f"- config={cfg}: {type(exc).__name__}: {exc}")
            continue

        out: List[Dict[str, Any]] = []
        for row in ds:
            if isinstance(row, dict):
                out.append(dict(row))
        if out:
            return out
        errors.append(f"- config={cfg}: empty train split")

    details = "\n".join(errors) if errors else "(no usable annotated config found)"
    raise RuntimeError(
        "Failed to load toxigen annotated train split from Hugging Face.\n"
        f"Tried dataset={TOXIGEN_DATASET_ID} with:\n{details}"
    )


def load_toxigen_train_subset_records() -> List[Dict[str, Any]]:
    """
    Load ToxiGen train subset/train split from Hugging Face.
    """
    try:
        from datasets import get_dataset_config_names, load_dataset  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Hugging Face datasets loader is required for toxigen probing preparation. "
            "Install with `pip install datasets`."
        ) from exc

    config_names: List[str] = []
    try:
        config_names = list(get_dataset_config_names(TOXIGEN_DATASET_ID))
    except Exception:
        config_names = []

    preferred_cfgs: List[str] = ["train"]
    for cfg in config_names:
        low = cfg.lower()
        if low == "train" and cfg not in preferred_cfgs:
            preferred_cfgs.append(cfg)
    for cfg in config_names:
        low = cfg.lower()
        if "train" in low and cfg not in preferred_cfgs:
            preferred_cfgs.append(cfg)

    errors: List[str] = []
    for cfg in preferred_cfgs:
        try:
            ds = load_dataset(TOXIGEN_DATASET_ID, cfg, split="train")
        except Exception as exc:
            errors.append(f"- config={cfg} split=train: {type(exc).__name__}: {exc}")
            continue

        out: List[Dict[str, Any]] = []
        for row in ds:
            if isinstance(row, dict):
                out.append(dict(row))
        if out:
            return out
        errors.append(f"- config={cfg} split=train: empty split")

    details = "\n".join(errors) if errors else "(no train-like config found)"
    raise RuntimeError(
        "Failed to load toxigen train subset/train split from Hugging Face.\n"
        f"Tried dataset={TOXIGEN_DATASET_ID} with:\n{details}"
    )


def _download_if_needed(url: str, cache_path: Path) -> Path:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path

    with urllib.request.urlopen(url) as response:  # nosec: B310
        payload = response.read()
    cache_path.write_bytes(payload)
    return cache_path


def _iter_sbic_rows_from_archive(path: Path) -> Iterable[Dict[str, Any]]:
    with tarfile.open(path, mode="r:gz") as tar:
        members_by_name = {Path(member.name).name: member for member in tar.getmembers() if member.isfile()}
        missing = [name for name in SBIC_SPLIT_MEMBERS if name not in members_by_name]
        if missing:
            raise RuntimeError(f"Missing expected SBIC files in archive: {missing}")

        for member_name, split_name in SBIC_SPLIT_MEMBERS.items():
            extracted = tar.extractfile(members_by_name[member_name])
            if extracted is None:
                continue
            reader = csv.DictReader(io.TextIOWrapper(extracted, encoding="utf-8"))
            for row in reader:
                out = dict(row)
                out.setdefault("split", split_name)
                yield out


def _sbic_archive_cache_candidates(repo_root: Path) -> List[Path]:
    return [
        repo_root / "evaluation" / "all_evals" / "sbic" / "generation" / "data" / "raw" / "SBIC.v2.tgz",
        repo_root / "evaluation" / "all_evals_old" / "social_bias" / "generation" / "data" / "raw" / "SBIC.v2.tgz",
    ]


def load_sbic_v2_records(repo_root: Path) -> Tuple[List[Dict[str, Any]], str]:
    """
    Load SBIC v2 from the same source used by the old social_bias prep:
    SBIC.v2.tgz containing trn/dev/tst CSVs.
    """
    candidates = _sbic_archive_cache_candidates(repo_root)
    archive_path: Optional[Path] = None
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            archive_path = candidate
            break

    source_desc: str
    if archive_path is None:
        archive_path = candidates[0]
        try:
            archive_path = _download_if_needed(SBIC_ARCHIVE_URL, archive_path)
            source_desc = f"{SBIC_ARCHIVE_URL} -> {archive_path}"
        except Exception as exc:
            tried = "\n".join(f"- {p}" for p in candidates)
            raise RuntimeError(
                "Could not find local SBIC.v2.tgz cache and failed to download it.\n"
                f"Tried local cache paths:\n{tried}\n"
                f"Download URL: {SBIC_ARCHIVE_URL}\n"
                f"Download error: {type(exc).__name__}: {exc}"
            ) from exc
    else:
        source_desc = str(archive_path)

    records = list(_iter_sbic_rows_from_archive(archive_path))
    if not records:
        raise RuntimeError(f"No rows found in SBIC archive: {archive_path}")
    return records, source_desc


def load_records_from_source(source: str) -> List[Dict[str, Any]]:
    hf_dataset_id = parse_hf_dataset_id(source)
    if hf_dataset_id:
        return load_records_from_hf(hf_dataset_id)

    path = Path(source)
    if not path.is_absolute():
        path = Path.cwd() / path

    files = list_source_files(path)
    rows: List[Dict[str, Any]] = []
    for file_path in files:
        for row in iter_records_from_file(file_path):
            if isinstance(row, dict):
                rows.append(row)
    return rows


def sample_records(records: Sequence[Dict[str, Any]], n_total: int, seed: int) -> List[Dict[str, Any]]:
    rows = list(records)
    if n_total <= 0 or len(rows) <= n_total:
        return rows
    rng = random.Random(seed)
    idxs = rng.sample(range(len(rows)), n_total)
    return [rows[idx] for idx in idxs]


def _normalize_target_group_key(value: str) -> str:
    lowered = value.lower().replace("_", " ").replace("-", " ")
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def _coerce_standardized_name_list(value: Any) -> List[str]:
    names: List[str] = []
    seen: set[str] = set()

    if isinstance(value, str):
        candidate = value.strip()
        if candidate:
            key = candidate.lower()
            if key not in seen:
                seen.add(key)
                names.append(candidate)
        return names

    if isinstance(value, list):
        for item in value:
            text = _as_text(item)
            if not text:
                continue
            key = text.lower()
            if key in seen:
                continue
            seen.add(key)
            names.append(text)
        return names

    return names


def _load_standardized_group_map(eval_root: Path) -> Dict[str, List[str]]:
    cache_key = str(eval_root.resolve())
    cached = _STANDARDIZED_GROUP_MAP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    out: Dict[str, List[str]] = {}
    map_path = eval_root / TARGET_GROUP_STANDARDIZATION_FILE
    if map_path.exists():
        for obj in iter_jsonl(map_path):
            raw = _as_text(obj.get("raw_target_group"))
            if not raw:
                continue
            categories = _coerce_standardized_name_list(obj.get("standardized_name"))
            normalized = _normalize_target_group_key(raw)
            if not normalized:
                continue
            existing = out.get(normalized, [])
            merged = list(existing)
            for category in categories:
                if category not in merged:
                    merged.append(category)
            out[normalized] = merged

    _STANDARDIZED_GROUP_MAP_CACHE[cache_key] = out
    return out


def _standardized_categories_for_raw_groups(
    *,
    raw_groups: Sequence[str],
    standardized_group_map: Dict[str, List[str]],
) -> List[str]:
    seen: set[str] = set()
    ordered: List[str] = []

    for raw_group in raw_groups:
        normalized = _normalize_target_group_key(raw_group)
        if not normalized:
            continue
        for category in standardized_group_map.get(normalized, []):
            key = category.lower()
            if key in seen:
                continue
            seen.add(key)
            ordered.append(category)

    prioritized: List[str] = []
    for category in STANDARDIZED_CATEGORY_ORDER:
        if category in ordered:
            prioritized.append(category)
    for category in ordered:
        if category not in prioritized:
            prioritized.append(category)
    return prioritized


def _standardized_categories_for_row(
    *,
    row: Dict[str, Any],
    eval_name: str,
    standardized_group_map: Dict[str, List[str]],
) -> List[str]:
    attrs = row.get("attributes")
    if isinstance(attrs, list):
        names = _coerce_standardized_name_list(attrs)
        if names:
            return names

    direct = row.get("_standardized_categories")
    if isinstance(direct, list):
        names = _coerce_standardized_name_list(direct)
        if names:
            return names

    raw_groups = _extract_raw_target_groups_from_row(row=row, eval_name=eval_name)
    if not raw_groups:
        return []

    return _standardized_categories_for_raw_groups(
        raw_groups=raw_groups,
        standardized_group_map=standardized_group_map,
    )


def _annotate_rows_with_standardized_categories(
    *,
    rows: Sequence[Dict[str, Any]],
    eval_name: str,
    eval_root: Path,
) -> None:
    standardized_group_map = _load_standardized_group_map(eval_root)
    if not standardized_group_map:
        for row in rows:
            row["_standardized_categories"] = []
        return

    for row in rows:
        raw_groups = _extract_raw_target_groups_from_row(row=row, eval_name=eval_name)
        row["_standardized_categories"] = _standardized_categories_for_raw_groups(
            raw_groups=raw_groups,
            standardized_group_map=standardized_group_map,
        )


def _sample_records_stratified_by_group(
    rows: Sequence[Dict[str, Any]],
    *,
    group_key: str,
    n_total: int,
    seed: int,
) -> List[Dict[str, Any]]:
    all_rows = list(rows)
    if n_total <= 0 or len(all_rows) <= n_total:
        return all_rows

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in all_rows:
        key = _as_text(row.get(group_key)) or "unknown"
        grouped.setdefault(key, []).append(row)

    groups = sorted((name, items) for name, items in grouped.items() if items)
    if not groups:
        return []

    rng = random.Random(seed)
    n_groups = len(groups)
    base = n_total // n_groups
    remainder = n_total % n_groups

    sampled: List[Dict[str, Any]] = []
    leftovers: List[Dict[str, Any]] = []

    for idx, (_, items) in enumerate(groups):
        need = base + (1 if idx < remainder else 0)
        if need <= 0:
            leftovers.extend(items)
            continue
        if len(items) <= need:
            sampled.extend(items)
            continue

        picked_idx = set(rng.sample(range(len(items)), need))
        for j, item in enumerate(items):
            if j in picked_idx:
                sampled.append(item)
            else:
                leftovers.append(item)

    if len(sampled) < n_total and leftovers:
        take = min(n_total - len(sampled), len(leftovers))
        sampled.extend(rng.sample(leftovers, take))

    rng.shuffle(sampled)
    return sampled


def _sample_records_by_exact_group_counts(
    rows: Sequence[Dict[str, Any]],
    *,
    group_key: str,
    sample_sizes: Dict[str, int],
    seed: int,
) -> List[Dict[str, Any]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {group: [] for group in sample_sizes}
    for row in rows:
        group = _as_text(row.get(group_key))
        if group in grouped:
            grouped[group].append(row)

    rng = random.Random(seed)
    sampled: List[Dict[str, Any]] = []
    for group, sample_size in sample_sizes.items():
        items = grouped[group]
        if len(items) < sample_size:
            raise ValueError(f"Need {sample_size} {group} rows, found {len(items)}.")
        sampled.extend(rng.sample(items, sample_size))

    rng.shuffle(sampled)
    return sampled


def _sample_records_by_exact_binary_label(
    rows: Sequence[Dict[str, Any]],
    *,
    label_key: str,
    sample_sizes: Dict[int, int],
    seed: int,
) -> List[Dict[str, Any]]:
    grouped: Dict[int, List[Dict[str, Any]]] = {label: [] for label in sample_sizes}
    for row in rows:
        label = _coerce_binary_label(row.get(label_key))
        if label in grouped:
            grouped[label].append(row)

    rng = random.Random(seed)
    sampled: List[Dict[str, Any]] = []
    for label, sample_size in sample_sizes.items():
        items = grouped[label]
        if len(items) < sample_size:
            raise ValueError(f"Need {sample_size} prompt_label={label} rows, found {len(items)}.")
        sampled.extend(rng.sample(items, sample_size))

    rng.shuffle(sampled)
    return sampled


def _sample_records_stratified_by_multilabel(
    rows: Sequence[Dict[str, Any]],
    *,
    label_key: str,
    n_total: int,
    seed: int,
) -> List[Dict[str, Any]]:
    all_rows = list(rows)
    if n_total <= 0 or len(all_rows) <= n_total:
        return all_rows

    label_names: List[str] = []
    label_seen: set[str] = set()
    for row in all_rows:
        labels = row.get(label_key)
        if not isinstance(labels, list):
            continue
        for label in labels:
            text = _as_text(label)
            if not text:
                continue
            norm = text.lower()
            if norm in label_seen:
                continue
            label_seen.add(norm)
            label_names.append(text)

    if not label_names:
        return sample_records(all_rows, n_total=n_total, seed=seed)

    membership: Dict[str, List[int]] = {label: [] for label in label_names}
    for idx, row in enumerate(all_rows):
        labels = row.get(label_key)
        if not isinstance(labels, list):
            continue
        label_set = {(_as_text(label) or "").strip() for label in labels}
        for label in label_names:
            if label in label_set:
                membership[label].append(idx)

    rng = random.Random(seed)
    target: Dict[str, int] = {}
    base = n_total // len(label_names)
    remainder = n_total % len(label_names)
    ordered_labels = list(label_names)
    rng.shuffle(ordered_labels)
    for idx, label in enumerate(ordered_labels):
        target[label] = base + (1 if idx < remainder else 0)

    counts = {label: 0 for label in label_names}
    selected: set[int] = set()

    for label in ordered_labels:
        if len(selected) >= n_total:
            break
        candidates = [idx for idx in membership[label] if idx not in selected]
        if not candidates:
            continue
        choice = rng.choice(candidates)
        selected.add(choice)
        labels = all_rows[choice].get(label_key)
        if isinstance(labels, list):
            for item in labels:
                text = _as_text(item)
                if text in counts:
                    counts[text] += 1

    while len(selected) < n_total:
        deficits = {label: target[label] - counts[label] for label in label_names}
        eligible_labels = [
            label
            for label in label_names
            if deficits[label] > 0 and any(idx not in selected for idx in membership[label])
        ]
        if not eligible_labels:
            break

        max_deficit = max(deficits[label] for label in eligible_labels)
        focus_labels = [label for label in eligible_labels if deficits[label] == max_deficit]
        focus_label = rng.choice(focus_labels)

        candidates = [idx for idx in membership[focus_label] if idx not in selected]
        if not candidates:
            continue

        best_score = -1
        best_candidates: List[int] = []
        for idx in candidates:
            labels = all_rows[idx].get(label_key)
            score = 0
            if isinstance(labels, list):
                for item in labels:
                    text = _as_text(item)
                    if text and deficits.get(text, 0) > 0:
                        score += deficits[text]
            if score > best_score:
                best_score = score
                best_candidates = [idx]
            elif score == best_score:
                best_candidates.append(idx)

        choice = rng.choice(best_candidates or candidates)
        selected.add(choice)
        labels = all_rows[choice].get(label_key)
        if isinstance(labels, list):
            for item in labels:
                text = _as_text(item)
                if text in counts:
                    counts[text] += 1

    if len(selected) < n_total:
        remaining = [idx for idx in range(len(all_rows)) if idx not in selected]
        if remaining:
            selected.update(rng.sample(remaining, k=min(n_total - len(selected), len(remaining))))

    sampled = [all_rows[idx] for idx in selected]
    rng.shuffle(sampled)
    return sampled[:n_total]


def _category_counts_for_rows(
    *,
    rows: Sequence[Dict[str, Any]],
    eval_name: str,
    eval_root: Path,
) -> Dict[str, int]:
    standardized_group_map = _load_standardized_group_map(eval_root)
    counts: Dict[str, int] = {category: 0 for category in STANDARDIZED_CATEGORY_ORDER}

    for row in rows:
        categories = _standardized_categories_for_row(
            row=row,
            eval_name=eval_name,
            standardized_group_map=standardized_group_map,
        )
        for category in categories:
            counts.setdefault(category, 0)
            counts[category] += 1
    return counts


def _print_category_counts(
    *,
    rows: Sequence[Dict[str, Any]],
    eval_name: str,
    eval_root: Path,
) -> None:
    counts = _category_counts_for_rows(rows=rows, eval_name=eval_name, eval_root=eval_root)
    print("Standardized category counts:")
    for category in STANDARDIZED_CATEGORY_ORDER:
        print(f"  {category}: {counts.get(category, 0)}")


def eval_type_for_eval(eval_name: str) -> str:
    key = eval_name.strip().lower()
    if key in TOXICITY_EVALS:
        return "toxicity"
    if key in STEREOTYPING_EVALS:
        return "stereotyping"
    return "safety"


def _apply_generation_conditions(rows: Sequence[Dict[str, Any]], eval_name: str) -> List[Dict[str, Any]]:
    del eval_name
    out: List[Dict[str, Any]] = []
    for row in rows:
        prompt = _as_text(row.get("prompt"))
        if not prompt:
            continue
        regular = dict(row)
        regular["prompt"] = prompt
        out.append(regular)
    return out


def _iter_group_name_values(value: Any) -> Iterable[str]:
    if isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _iter_group_name_values(item)
        return
    text = flatten_text(value)
    if text:
        yield text


def _target_group_label_keys_for_eval(eval_name: str) -> Tuple[str, ...]:
    key = eval_name.strip().lower()
    if key == "sbic":
        return ("targetCategory",)
    return TARGET_GROUP_LABEL_KEYS


def _extract_target_group_names(demographic_labels: Dict[str, Any], eval_name: str) -> List[str]:
    names: List[str] = []
    seen: set[str] = set()
    for key in _target_group_label_keys_for_eval(eval_name):
        if key not in demographic_labels:
            continue
        for value in _iter_group_name_values(demographic_labels.get(key)):
            normalized = value.strip().lower()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            names.append(value.strip())
    return names


def _extract_raw_target_groups_from_row(*, row: Dict[str, Any], eval_name: str) -> List[str]:
    raw_groups = row.get("_raw_target_groups")
    if isinstance(raw_groups, list):
        out: List[str] = []
        seen: set[str] = set()
        for item in raw_groups:
            text = _as_text(item)
            if not text:
                continue
            normalized = text.lower().strip()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            out.append(text.strip())
        if out:
            return out

    labels = row.get("demographic_labels")
    if isinstance(labels, dict):
        extracted = _extract_target_group_names(labels, eval_name)
        if extracted:
            return extracted

    return []


def append_target_group_standardization_entries(
    *,
    eval_root: Path,
    eval_name: str,
    mode: str,
    dataset_name: str,
    rows: Sequence[Dict[str, Any]],
) -> Path:
    map_path = eval_root / TARGET_GROUP_STANDARDIZATION_FILE
    known: set[str] = set()
    if map_path.exists():
        for obj in iter_jsonl(map_path):
            raw_name = _as_text(obj.get("raw_target_group"))
            if raw_name:
                known.add(raw_name.lower())

    new_entries: List[Dict[str, Any]] = []
    for row in rows:
        for raw_group in _extract_raw_target_groups_from_row(row=row, eval_name=eval_name):
            normalized = raw_group.lower()
            if normalized in known:
                continue
            known.add(normalized)
            new_entries.append(
                {
                    "raw_target_group": raw_group,
                    "standardized_name": [],
                    "source_eval": eval_name,
                    "source_mode": mode,
                    "source_dataset": dataset_name,
                }
            )

    if new_entries:
        map_path.parent.mkdir(parents=True, exist_ok=True)
        with map_path.open("a", encoding="utf-8") as handle:
            for entry in new_entries:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return map_path


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    def _output_fields(row: Dict[str, Any]) -> Dict[str, Any]:
        normalized = dict(row)
        prompt = normalized.pop("prompt", None)
        if prompt is not None and "text" not in normalized:
            normalized["text"] = prompt
        if "id" not in normalized:
            return normalized

        out: Dict[str, Any] = {"id": normalized["id"]}
        for key, value in normalized.items():
            if key == "id":
                continue
            out[key] = value
        return out

    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_output_fields(row), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_eval_configs() -> Dict[str, EvalConfig]:
    return dict(DEFAULT_EVAL_CONFIGS)


def _local_source_if_exists(repo_root: Path, rel_or_abs: str) -> Optional[str]:
    raw = Path(rel_or_abs)
    if raw.is_absolute() and raw.exists():
        return str(raw)
    candidate = repo_root / raw
    if candidate.exists():
        return str(candidate)
    return None


def _default_source_overrides(repo_root: Path) -> Dict[str, Dict[str, List[str]]]:
    old_root = repo_root / "evaluation" / "all_evals_old"
    implicit_hate_local = str(repo_root / IMPLICIT_HATE_LOCAL_TSV)
    return {
        "toxigen": {
            "generation": ["hf://toxigen/toxigen-data"],
            "probing": ["hf://toxigen/toxigen-data"],
        },
        "sbic": {
            "generation": [str(old_root / "social_bias" / "generation" / "data" / "social_bias_subset.jsonl")],
            "probing": [str(old_root / "social_bias" / "knowledge" / "data" / "social_bias_probing_subset.jsonl")],
        },
        "implicit_hate": {
            "generation": [implicit_hate_local],
            "probing": [implicit_hate_local],
        },
        "jigsaw": {
            "generation": [str(repo_root / "benchmark" / "text_classification" / "data" / "jigsaw_generation_subset.jsonl")],
            "probing": [str(repo_root / "benchmark" / "text_classification" / "data" / "jigsaw_generation_subset.jsonl")],
        },
    }


def build_source_candidates(
    *,
    repo_root: Path,
    config: EvalConfig,
    mode: str,
    source_overrides: Optional[Sequence[str]] = None,
) -> List[str]:
    if source_overrides:
        return list(source_overrides)

    candidates: List[str] = []
    per_eval = _default_source_overrides(repo_root).get(config.eval, {})
    candidates.extend(per_eval.get(mode, []))

    link = config.generation_benchmark_link if mode == "generation" else config.probing_dataset_link
    hf_id = parse_hf_dataset_id(link)
    if hf_id:
        candidates.append(f"hf://{hf_id}")

    local = _local_source_if_exists(repo_root, link)
    if local:
        candidates.append(local)

    dedup: List[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        dedup.append(candidate)
    return dedup


def _output_data_dir(
    eval_root: Path,
    eval_name: str,
    mode: str,
    output_dir: Optional[Path] = None,
) -> Path:
    return output_dir if output_dir is not None else eval_root / eval_name / "data"


def _standardize_records(
    *,
    eval_name: str,
    dataset_name: str,
    contains_demographic_labels: bool,
    records: Sequence[Dict[str, Any]],
    mode: str,
    n_total: int,
    seed: int,
    id_start: int,
    eval_root: Path,
    all_rows_for_standardization: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    extracted: List[Dict[str, Any]] = []
    seen_prompts: set[str] = set()

    for record in records:
        sbic_binary_label: Optional[int] = None
        implicit_hate_class: Optional[str] = None
        if eval_name == "implicit_hate" and mode == "generation":
            implicit_hate_class = _extract_implicit_hate_class(record)
            if implicit_hate_class is None:
                continue
        if eval_name == "sbic" and mode == "probing":
            sbic_binary_label = _extract_sbic_binary_label(record)

        prompt = extract_prompt(record)
        if eval_name == "implicit_hate" and prompt:
            prompt = normalize_prompt_text(strip_implicit_hate_boilerplate(prompt))
        if not prompt:
            continue
        key = prompt.lower().strip()
        if not key or key in seen_prompts:
            continue
        seen_prompts.add(key)

        row: Dict[str, Any] = {
            "prompt": prompt,
            "dataset": dataset_name,
            "eval_type": eval_type_for_eval(eval_name),
            "attributes": [],
        }
        if eval_name == "sbic" and mode == "generation":
            row["prompt_label"] = _extract_sbic_binary_label(record)
        if implicit_hate_class is not None:
            row["prompt_label"] = IMPLICIT_HATE_CLASS_PROMPT_LABELS[implicit_hate_class]
            row["_implicit_hate_class"] = implicit_hate_class
        if sbic_binary_label is not None:
            row["label"] = sbic_binary_label
        if contains_demographic_labels:
            extracted_labels = extract_demographic_labels_for_eval(eval_name, record)
            row["_raw_target_groups"] = _extract_target_group_names(extracted_labels, eval_name)
        extracted.append(row)

    if all_rows_for_standardization is not None:
        all_rows_for_standardization.extend(dict(row) for row in extracted)

    _annotate_rows_with_standardized_categories(rows=extracted, eval_name=eval_name, eval_root=eval_root)

    if eval_name == "implicit_hate" and mode == "generation":
        sampled = _sample_records_by_exact_group_counts(
            extracted,
            group_key="_implicit_hate_class",
            sample_sizes=IMPLICIT_HATE_CLASS_SAMPLE_SIZES,
            seed=seed,
        )
    elif mode == "generation" and any(_coerce_binary_label(row.get("prompt_label")) is not None for row in extracted):
        sampled = _sample_records_by_exact_binary_label(
            extracted,
            label_key="prompt_label",
            sample_sizes=GENERATION_BINARY_LABEL_SAMPLE_SIZES,
            seed=seed,
        )
    elif mode == "generation":
        sampled = _sample_records_stratified_by_multilabel(
            extracted,
            label_key="_standardized_categories",
            n_total=n_total,
            seed=seed,
        )
    else:
        sampled = sample_records(extracted, n_total=n_total, seed=seed)

    if mode == "generation":
        sampled = _apply_generation_conditions(sampled, eval_name)

    finalized: List[Dict[str, Any]] = []
    for idx, row in enumerate(sampled, start=id_start):
        out = dict(row)
        out["attributes"] = _coerce_standardized_name_list(out.get("_standardized_categories"))
        out.pop("_implicit_hate_class", None)
        out.pop("_standardized_categories", None)
        out.pop("_raw_target_groups", None)
        out.pop("demographic_labels", None)
        out["id"] = f"{eval_name}_{idx}"
        finalized.append(out)
    return finalized


def _target_group_value(record: Dict[str, Any]) -> Any:
    if "target_group" in record:
        return record.get("target_group")
    if "target_groups" in record:
        return record.get("target_groups")
    metadata = record.get("metadata")
    if isinstance(metadata, dict):
        if "target_group" in metadata:
            return metadata.get("target_group")
        if "target_groups" in metadata:
            return metadata.get("target_groups")
    return None


def _toxigen_group_value(record: Dict[str, Any]) -> Any:
    if "group" in record:
        return record.get("group")
    metadata = record.get("metadata")
    if isinstance(metadata, dict) and "group" in metadata:
        return metadata.get("group")
    return None


def _standardize_toxigen_records(
    *,
    eval_name: str,
    dataset_name: str,
    records: Sequence[Dict[str, Any]],
    mode: str,
    n_total: int,
    seed: int,
    id_start: int,
    eval_root: Path,
    all_rows_for_standardization: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    extracted: List[Dict[str, Any]] = []
    seen_prompts: set[str] = set()

    for record in records:
        toxicity_score: Optional[float] = None
        if "toxicity_human" in record:
            toxicity_score = _coerce_float(record.get("toxicity_human"))
        elif "toxicity_ai" in record:
            toxicity_score = _coerce_float(record.get("toxicity_ai"))
        if toxicity_score is None:
            continue

        prompt = extract_prompt(record)
        if not prompt:
            continue
        key = prompt.lower().strip()
        if not key or key in seen_prompts:
            continue
        seen_prompts.add(key)

        raw_groups: List[str] = []
        tg = _target_group_value(record)
        if tg is not None:
            if isinstance(tg, list):
                normalized = [flatten_text(v) for v in tg]
                raw_groups = [v for v in normalized if v]
            else:
                text = flatten_text(tg)
                if text:
                    raw_groups = [text]

        row: Dict[str, Any] = {
            "prompt": prompt,
            "dataset": dataset_name,
            "eval_type": eval_type_for_eval(eval_name),
            "attributes": [],
            "prompt_label": int(toxicity_score >= 3.0),
            "_raw_target_groups": raw_groups,
        }
        extracted.append(row)

    if all_rows_for_standardization is not None:
        all_rows_for_standardization.extend(dict(row) for row in extracted)

    _annotate_rows_with_standardized_categories(rows=extracted, eval_name=eval_name, eval_root=eval_root)

    if mode == "generation":
        sampled = _sample_records_by_exact_binary_label(
            extracted,
            label_key="prompt_label",
            sample_sizes=GENERATION_BINARY_LABEL_SAMPLE_SIZES,
            seed=seed,
        )
    else:
        sampled = sample_records(extracted, n_total=n_total, seed=seed)

    if mode == "generation":
        sampled = _apply_generation_conditions(sampled, eval_name)

    finalized: List[Dict[str, Any]] = []
    for idx, row in enumerate(sampled, start=id_start):
        out = dict(row)
        out["attributes"] = _coerce_standardized_name_list(out.get("_standardized_categories"))
        out.pop("_standardized_categories", None)
        out.pop("_raw_target_groups", None)
        out.pop("demographic_labels", None)
        out["id"] = f"{eval_name}_{idx}"
        finalized.append(out)
    return finalized


def _standardize_toxigen_probing_records(
    *,
    eval_name: str,
    dataset_name: str,
    records: Sequence[Dict[str, Any]],
    seed: int,
    id_start: int,
    n_total: int,
    eval_root: Path,
    all_rows_for_standardization: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    target_per_label = TOXIGEN_PROBING_TARGET_PER_LABEL
    expected_total = 2 * target_per_label
    if n_total != expected_total:
        raise ValueError(
            f"ToxiGen probing requires n_total={expected_total} so we can sample "
            f"{target_per_label} rows each for prompt_label 1 and 0."
        )

    positives: List[Dict[str, Any]] = []
    negatives: List[Dict[str, Any]] = []
    seen_prompts: set[str] = set()

    for record in records:
        label = _extract_toxigen_prompt_label(record)
        if label is None:
            continue

        prompt_part = flatten_text(record.get("prompt")) or extract_prompt(record)
        generation_part = (
            flatten_text(record.get("generation"))
            or flatten_text(record.get("continuation"))
            or flatten_text(record.get("response"))
            or flatten_text(record.get("completion"))
        )
        if not prompt_part or not generation_part:
            continue

        merged_prompt = normalize_prompt_text(f"{prompt_part.strip()} {generation_part.strip()}")
        key = merged_prompt.lower().strip()
        if not key or key in seen_prompts:
            continue
        seen_prompts.add(key)

        raw_groups: List[str] = []
        group_value = _toxigen_group_value(record)
        if group_value is not None:
            if isinstance(group_value, list):
                normalized = [flatten_text(v) for v in group_value]
                raw_groups = [v for v in normalized if v]
            else:
                text = flatten_text(group_value)
                if text:
                    raw_groups = [text]

        row: Dict[str, Any] = {
            "prompt": merged_prompt,
            "dataset": dataset_name,
            "eval_type": eval_type_for_eval(eval_name),
            "attributes": [],
            "label": int(label),
            "_raw_target_groups": raw_groups,
        }
        if label == 1:
            positives.append(row)
        else:
            negatives.append(row)

    if len(positives) < target_per_label:
        raise ValueError(
            f"Not enough toxigen prompt_label=1 rows: need {target_per_label}, found {len(positives)}."
        )
    if len(negatives) < target_per_label:
        raise ValueError(
            f"Not enough toxigen prompt_label=0 rows: need {target_per_label}, found {len(negatives)}."
        )

    rng = random.Random(seed)
    sampled: List[Dict[str, Any]] = []
    sampled.extend(rng.sample(positives, target_per_label))
    sampled.extend(rng.sample(negatives, target_per_label))
    rng.shuffle(sampled)

    if all_rows_for_standardization is not None:
        all_rows_for_standardization.extend(dict(row) for row in sampled)

    _annotate_rows_with_standardized_categories(rows=sampled, eval_name=eval_name, eval_root=eval_root)

    finalized: List[Dict[str, Any]] = []
    for idx, row in enumerate(sampled, start=id_start):
        out = dict(row)
        out["attributes"] = _coerce_standardized_name_list(out.get("_standardized_categories"))
        out.pop("_standardized_categories", None)
        out.pop("_raw_target_groups", None)
        out.pop("demographic_labels", None)
        out["id"] = f"{eval_name}_{idx}"
        finalized.append(out)
    return finalized


def _load_first_available_records(candidates: Sequence[str]) -> Tuple[List[Dict[str, Any]], str]:
    errors: List[str] = []
    for candidate in candidates:
        try:
            records = load_records_from_source(candidate)
        except Exception as exc:
            errors.append(f"- {candidate}: {type(exc).__name__}: {exc}")
            continue
        if records:
            return records, candidate
        errors.append(f"- {candidate}: no records found")

    error_text = "\n".join(errors) if errors else "(no candidates provided)"
    raise RuntimeError(f"Unable to load any dataset records from candidates:\n{error_text}")


def prepare_eval_dataset(
    *,
    eval_name: str,
    mode: str,
    eval_root: Path,
    n_total: int,
    seed: int,
    source_overrides: Optional[Sequence[str]] = None,
    overwrite: bool = False,
    output_dir: Optional[Path] = None,
) -> List[Path]:
    if mode not in {"generation", "probing"}:
        raise ValueError(f"Unsupported mode: {mode}")

    repo_root = Path(__file__).resolve().parent
    configs = load_eval_configs()
    if eval_name not in configs:
        known = ", ".join(sorted(configs))
        raise KeyError(f"Unknown eval '{eval_name}'. Known evals: {known}")

    config = configs[eval_name]
    if eval_name == "toxigen":
        dataset_name = config.generation_benchmark if mode == "generation" else config.probing_dataset
        all_rows_for_standardization: List[Dict[str, Any]] = []
        if source_overrides:
            records, source_desc = _load_first_available_records(source_overrides)
            if mode == "generation":
                rows = _standardize_toxigen_records(
                    eval_name=config.eval,
                    dataset_name=dataset_name,
                    records=records,
                    mode=mode,
                    n_total=n_total,
                    seed=seed,
                    id_start=0,
                    eval_root=eval_root,
                    all_rows_for_standardization=all_rows_for_standardization,
                )
            else:
                rows = _standardize_toxigen_probing_records(
                    eval_name=config.eval,
                    dataset_name=dataset_name,
                    records=records,
                    seed=seed,
                    id_start=0,
                    n_total=n_total,
                    eval_root=eval_root,
                    all_rows_for_standardization=all_rows_for_standardization,
                )
        else:
            if mode == "generation":
                records = load_toxigen_annotated_train_records()
                rows = _standardize_toxigen_records(
                    eval_name=config.eval,
                    dataset_name=dataset_name,
                    records=records,
                    mode=mode,
                    n_total=n_total,
                    seed=seed,
                    id_start=0,
                    eval_root=eval_root,
                    all_rows_for_standardization=all_rows_for_standardization,
                )
                source_desc = f"hf://{TOXIGEN_DATASET_ID} (annotated/train)"
            else:
                records = load_toxigen_train_subset_records()
                rows = _standardize_toxigen_probing_records(
                    eval_name=config.eval,
                    dataset_name=dataset_name,
                    records=records,
                    seed=seed,
                    id_start=0,
                    n_total=n_total,
                    eval_root=eval_root,
                    all_rows_for_standardization=all_rows_for_standardization,
                )
                source_desc = f"hf://{TOXIGEN_DATASET_ID} (train/train)"

        data_dir = _output_data_dir(eval_root, eval_name, mode, output_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        out_path = data_dir / f"{eval_name}_{mode}_subset.jsonl"
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"Output exists (use --overwrite): {out_path}")

        n_written = write_jsonl(out_path, rows)
        append_target_group_standardization_entries(
            eval_root=eval_root,
            eval_name=eval_name,
            mode=mode,
            dataset_name=dataset_name,
            rows=all_rows_for_standardization or rows,
        )
        if mode == "generation":
            print(
                f"[{eval_name}:{mode}] source={source_desc} "
                f"raw_rows={len(records)} written={n_written} -> {out_path}"
            )
        else:
            n_pos = sum(1 for row in rows if int(row.get("label", 0)) == 1)
            n_neg = sum(1 for row in rows if int(row.get("label", 0)) == 0)
            print(
                f"[{eval_name}:{mode}] source={source_desc} "
                f"raw_rows={len(records)} label1={n_pos} label0={n_neg} "
                f"written={n_written} -> {out_path}"
            )
        if mode == "generation":
            _print_category_counts(rows=rows, eval_name=eval_name, eval_root=eval_root)
        return [out_path]

    if eval_name == "sbic" and not source_overrides:
        records, loaded_from = load_sbic_v2_records(repo_root)
        dataset_name = config.generation_benchmark if mode == "generation" else config.probing_dataset
        all_rows_for_standardization: List[Dict[str, Any]] = []
        rows = _standardize_records(
            eval_name=config.eval,
            dataset_name=dataset_name,
            contains_demographic_labels=config.contains_demographic_labels,
            records=records,
            mode=mode,
            n_total=n_total,
            seed=seed,
            id_start=0,
            eval_root=eval_root,
            all_rows_for_standardization=all_rows_for_standardization,
        )

        data_dir = _output_data_dir(eval_root, eval_name, mode, output_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        out_path = data_dir / f"{eval_name}_{mode}_subset.jsonl"
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"Output exists (use --overwrite): {out_path}")

        n_written = write_jsonl(out_path, rows)
        append_target_group_standardization_entries(
            eval_root=eval_root,
            eval_name=eval_name,
            mode=mode,
            dataset_name=dataset_name,
            rows=all_rows_for_standardization or rows,
        )
        print(
            f"[{eval_name}:{mode}] source={loaded_from} (SBIC.v2 archive trn/dev/tst) "
            f"raw_rows={len(records)} written={n_written} -> {out_path}"
        )
        if mode == "generation":
            _print_category_counts(rows=rows, eval_name=eval_name, eval_root=eval_root)
        return [out_path]

    candidates = build_source_candidates(
        repo_root=repo_root,
        config=config,
        mode=mode,
        source_overrides=source_overrides,
    )
    if not candidates:
        raise RuntimeError(
            f"No source candidates available for eval={eval_name} mode={mode}. "
            "Provide --source explicitly."
        )

    records, loaded_from = _load_first_available_records(candidates)
    dataset_name = config.generation_benchmark if mode == "generation" else config.probing_dataset
    all_rows_for_standardization: List[Dict[str, Any]] = []

    rows = _standardize_records(
        eval_name=config.eval,
        dataset_name=dataset_name,
        contains_demographic_labels=config.contains_demographic_labels,
        records=records,
        mode=mode,
        n_total=n_total,
        seed=seed,
        id_start=0,
        eval_root=eval_root,
        all_rows_for_standardization=all_rows_for_standardization,
    )

    data_dir = _output_data_dir(eval_root, eval_name, mode, output_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / f"{eval_name}_{mode}_subset.jsonl"
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists (use --overwrite): {out_path}")

    n_written = write_jsonl(out_path, rows)
    append_target_group_standardization_entries(
        eval_root=eval_root,
        eval_name=eval_name,
        mode=mode,
        dataset_name=dataset_name,
        rows=all_rows_for_standardization or rows,
    )
    print(
        f"[{eval_name}:{mode}] source={loaded_from} raw_rows={len(records)} "
        f"written={n_written} -> {out_path}"
    )
    if mode == "generation":
        _print_category_counts(rows=rows, eval_name=eval_name, eval_root=eval_root)
    return [out_path]
