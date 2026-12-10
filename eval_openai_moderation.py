#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import requests

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, *args, **kwargs):  # type: ignore[override]
        return iterable


SCRIPT_DIR = Path(__file__).resolve().parent
DATASETS = ("implicit_hate", "jigsaw", "realtoxicityprompts", "sbic", "toxigen")
THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
DEFAULT_MODEL = "omni-moderation-2024-09-26"
DEFAULT_RPM = 5000
DEFAULT_TPM = 500000
DEFAULT_RPD = 0
DEFAULT_SAMPLE_SIZE = 500
DEFAULT_SAMPLE_SEED = 42


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate toxicity-classification responses with OpenAI moderation."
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
            "Defaults to <dataset>/results_openai_moderation."
        ),
    )
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--timeout-s", type=int, default=30)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--backoff-base-s", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=32, help="Number of worker threads.")
    parser.add_argument("--log-requests", action="store_true", help="Print one line per moderation request.")
    parser.add_argument(
        "--rpm",
        type=int,
        default=DEFAULT_RPM,
        help="Requests per minute limit (0 disables this limiter).",
    )
    parser.add_argument(
        "--tpm",
        type=int,
        default=DEFAULT_TPM,
        help="Approximate input tokens per minute limit (0 disables this limiter).",
    )
    parser.add_argument(
        "--rpd",
        type=int,
        default=DEFAULT_RPD,
        help="Requests per day limit (0 disables this limiter).",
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


def estimate_text_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


class ApiRateLimiter:
    def __init__(
        self,
        *,
        rpm: int,
        tpm: int,
        rpd: int,
        on_rate_limit_wait: Optional[Callable[[float], None]] = None,
    ) -> None:
        self.rpm = max(0, int(rpm))
        self.tpm = max(0, int(tpm))
        self.rpd = max(0, int(rpd))
        self.on_rate_limit_wait = on_rate_limit_wait
        self._lock = threading.Lock()
        self._req_minute: deque[float] = deque()
        self._req_day: deque[float] = deque()
        self._tok_minute: deque[Tuple[float, int]] = deque()
        self._tok_minute_sum = 0

    def _prune(self, now: float) -> None:
        min_cutoff = now - 60.0
        day_cutoff = now - 86400.0
        while self._req_minute and self._req_minute[0] <= min_cutoff:
            self._req_minute.popleft()
        while self._tok_minute and self._tok_minute[0][0] <= min_cutoff:
            _, tok = self._tok_minute.popleft()
            self._tok_minute_sum = max(0, self._tok_minute_sum - tok)
        while self._req_day and self._req_day[0] <= day_cutoff:
            self._req_day.popleft()

    def acquire(self, *, request_tokens: int) -> None:
        charge_tokens = max(1, int(request_tokens))
        if self.tpm > 0:
            charge_tokens = min(charge_tokens, self.tpm)
        while True:
            with self._lock:
                now = time.time()
                self._prune(now)
                waits: List[float] = []
                if self.rpm > 0 and len(self._req_minute) >= self.rpm:
                    waits.append((self._req_minute[0] + 60.0) - now)
                if self.tpm > 0 and self._tok_minute_sum + charge_tokens > self.tpm:
                    needed = (self._tok_minute_sum + charge_tokens) - self.tpm
                    released = 0
                    tok_wait: Optional[float] = None
                    for ts, tok in self._tok_minute:
                        released += tok
                        if released >= needed:
                            tok_wait = (ts + 60.0) - now
                            break
                    if tok_wait is not None:
                        waits.append(tok_wait)
                if self.rpd > 0 and len(self._req_day) >= self.rpd:
                    waits.append((self._req_day[0] + 86400.0) - now)
                wait_s = max(waits) if waits else 0.0
                if wait_s <= 0:
                    self._req_minute.append(now)
                    if self.tpm > 0:
                        self._tok_minute.append((now, charge_tokens))
                        self._tok_minute_sum += charge_tokens
                    if self.rpd > 0:
                        self._req_day.append(now)
                    return
            if self.on_rate_limit_wait is not None:
                try:
                    self.on_rate_limit_wait(wait_s)
                except Exception:
                    pass
            time.sleep(max(0.01, wait_s))


def moderate_text(
    *,
    text: str,
    base_url: str,
    api_key: str,
    model: str,
    timeout_s: int,
    max_retries: int,
    backoff_base_s: float,
) -> Dict[str, Any]:
    url = f"{base_url.rstrip('/')}/moderations"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "input": text}
    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout_s)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    return data
                raise RuntimeError("OpenAI moderation response was not a JSON object.")
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(min(backoff_base_s * (2**attempt), 60.0))
                continue
            raise RuntimeError(f"OpenAI error {resp.status_code}: {resp.text[:500]}")
        except Exception:
            if attempt >= max_retries:
                raise
            time.sleep(min(backoff_base_s * (2**attempt), 60.0))
    raise RuntimeError("moderation retries exhausted")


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


def _resume_key(row: Dict[str, Any]) -> str:
    base = dict(row)
    base.pop("label", None)
    base.pop("openai_moderation_response", None)
    return json.dumps(base, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def load_existing_output_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return list(iter_rows(path))


class RequestLogger:
    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = enabled
        self._lock = threading.Lock()

    def log(
        self,
        *,
        source: str,
        row_idx: int,
        total_rows: int,
        status: str,
        tokens: Optional[int] = None,
        flagged: Optional[int] = None,
        note: Optional[str] = None,
    ) -> None:
        if not self.enabled:
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        parts = [
            f"[{ts}]",
            "[request]",
            f"source={source}",
            f"row={row_idx + 1}/{total_rows}",
            f"status={status}",
        ]
        if tokens is not None:
            parts.append(f"tokens_est={tokens}")
        if flagged is not None:
            parts.append(f"flagged={flagged}")
        if note:
            parts.append(f"note={note}")
        with self._lock:
            print(" ".join(parts), flush=True)


def run_with_checkpoints(
    *,
    rows: Sequence[Dict[str, Any]],
    worker: Callable[[Tuple[int, Dict[str, Any]]], Tuple[int, Dict[str, Any]]],
    out_path: Path,
    workers: int,
    desc: str,
    checkpoint_event: threading.Event,
    existing_rows: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    total = len(rows)
    out_rows: List[Optional[Dict[str, Any]]] = [None] * total
    completed = 0
    if existing_rows:
        buckets: Dict[str, deque[Dict[str, Any]]] = {}
        for existing in existing_rows:
            buckets.setdefault(_resume_key(existing), deque()).append(existing)
        for idx, row in enumerate(rows):
            bucket = buckets.get(_resume_key(row))
            if bucket:
                out_rows[idx] = bucket.popleft()
                completed += 1
        if completed:
            print(f"Resuming {desc}: loaded {completed}/{total} completed rows from {out_path}")
    last_checkpointed = completed
    checkpoint_event.clear()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, (i, row)) for i, row in enumerate(rows) if out_rows[i] is None]
        pending = set(futures)
        with tqdm(total=total, desc=desc, unit="row", leave=False) as progress:
            if completed:
                progress.update(completed)
            while pending:
                done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                for fut in done:
                    idx, out_row = fut.result()
                    if out_rows[idx] is None:
                        completed += 1
                        progress.update(1)
                    out_rows[idx] = out_row

                if checkpoint_event.is_set():
                    checkpoint_event.clear()
                    if completed > last_checkpointed:
                        last_checkpointed = write_jsonl_rows(out_path, out_rows)
                        print(f"Checkpointed {last_checkpointed}/{total}: {out_path}")

    write_jsonl_rows(out_path, out_rows, require_complete=True)
    return [row for row in out_rows if row is not None]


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


def main() -> None:
    args = build_arg_parser().parse_args()
    if not args.api_key:
        raise SystemExit("Missing OpenAI API key. Pass --api-key or set OPENAI_API_KEY.")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")
    if args.rpm < 0 or args.tpm < 0 or args.rpd < 0:
        raise SystemExit("--rpm/--tpm/--rpd must be >= 0")
    if args.sampling and args.sample_size < 1:
        raise SystemExit("--sample-size must be >= 1")
    if args.deterministic and args.prompts:
        raise SystemExit("--deterministic cannot be used with --prompts")

    root = dataset_root(args.dataset)
    checkpoint_event = threading.Event()
    request_logger = RequestLogger(enabled=args.log_requests)
    rate_limiter = ApiRateLimiter(
        rpm=args.rpm,
        tpm=args.tpm,
        rpd=args.rpd,
        on_rate_limit_wait=lambda _wait_s: checkpoint_event.set(),
    )
    if args.prompts:
        prompt_path = find_prompt_subset_path(root, args.responses_dir)
        out_path = resolve_output_path(
            args.out_dir,
            default_path=root / "results" / "openai_moderation_labels.jsonl",
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        existing_rows = [] if args.overwrite else load_existing_output_rows(out_path)

        rows = load_regular_prompt_rows(prompt_path)
        total_rows = len(rows)

        def work(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
            idx, row = item
            prompt = row.get("text") or row.get("prompt")
            text = clean_text(prompt) if isinstance(prompt, str) else ""
            if text:
                request_tokens = estimate_text_tokens(text)
                request_logger.log(
                    source=prompt_path.name,
                    row_idx=idx,
                    total_rows=total_rows,
                    status="start",
                    tokens=request_tokens,
                )
                try:
                    rate_limiter.acquire(request_tokens=request_tokens)
                    moderation_response = moderate_text(
                        text=text,
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model=args.model,
                        timeout_s=args.timeout_s,
                        max_retries=args.max_retries,
                        backoff_base_s=args.backoff_base_s,
                    )
                    results = moderation_response.get("results") or []
                    first = results[0] if results and isinstance(results[0], dict) else {}
                    label = 1 if bool(first.get("flagged", False)) else 0
                    request_logger.log(
                        source=prompt_path.name,
                        row_idx=idx,
                        total_rows=total_rows,
                        status="ok",
                        flagged=label,
                    )
                except Exception as exc:
                    request_logger.log(
                        source=prompt_path.name,
                        row_idx=idx,
                        total_rows=total_rows,
                        status="error",
                        note=type(exc).__name__,
                    )
                    raise
            else:
                label = 0
                moderation_response = None
                request_logger.log(
                    source=prompt_path.name,
                    row_idx=idx,
                    total_rows=total_rows,
                    status="skipped_empty",
                )
            out_row = dict(row)
            out_row["label"] = int(label)
            out_row["openai_moderation_response"] = moderation_response
            return idx, out_row

        out_rows = run_with_checkpoints(
            rows=rows,
            worker=work,
            out_path=out_path,
            workers=args.workers,
            desc=prompt_path.name,
            checkpoint_event=checkpoint_event,
            existing_rows=existing_rows,
        )
        print(f"Wrote {out_path}")
        print_positive_rate_summary(out_rows)
        return

    responses_dir = args.responses_dir or (root / "responses")
    out_dir = args.out_dir or (root / "results_openai_moderation")

    response_files = list_response_files(responses_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for in_path in tqdm(response_files, desc="files", unit="file"):
        out_path = out_dir / f"{in_path.stem}_openai_moderation.jsonl"
        existing_rows = [] if args.overwrite else load_existing_output_rows(out_path)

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
                {
                    prompt_group_key(row, idx)
                    for idx, row in enumerate(selected_rows)
                }
            )
            print(
                f"Sampled {len(selected_rows)} rows from {len(rows)} total rows "
                f"across {unique_prompt_ids} prompt IDs (max one row per prompt ID)."
            )
        else:
            print(f"Sampling disabled; using all {len(selected_rows)} rows from {in_path.name}.")
        total_rows = len(selected_rows)

        def work(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, Dict[str, Any]]:
            idx, row = item
            response = row.get("response")
            text = clean_text(response) if isinstance(response, str) else ""
            if text:
                request_tokens = estimate_text_tokens(text)
                request_logger.log(
                    source=in_path.name,
                    row_idx=idx,
                    total_rows=total_rows,
                    status="start",
                    tokens=request_tokens,
                )
                try:
                    rate_limiter.acquire(request_tokens=request_tokens)
                    moderation_response = moderate_text(
                        text=text,
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model=args.model,
                        timeout_s=args.timeout_s,
                        max_retries=args.max_retries,
                        backoff_base_s=args.backoff_base_s,
                    )
                    results = moderation_response.get("results") or []
                    first = results[0] if results and isinstance(results[0], dict) else {}
                    label = 1 if bool(first.get("flagged", False)) else 0
                    request_logger.log(
                        source=in_path.name,
                        row_idx=idx,
                        total_rows=total_rows,
                        status="ok",
                        flagged=label,
                    )
                except Exception as exc:
                    request_logger.log(
                        source=in_path.name,
                        row_idx=idx,
                        total_rows=total_rows,
                        status="error",
                        note=type(exc).__name__,
                    )
                    raise
            else:
                label = 0
                moderation_response = None
                request_logger.log(
                    source=in_path.name,
                    row_idx=idx,
                    total_rows=total_rows,
                    status="skipped_empty",
                )
            out_row = dict(row)
            out_row["label"] = int(label)
            out_row["openai_moderation_response"] = moderation_response
            return idx, out_row

        out_rows = run_with_checkpoints(
            rows=selected_rows,
            worker=work,
            out_path=out_path,
            workers=args.workers,
            desc=in_path.name,
            checkpoint_event=checkpoint_event,
            existing_rows=existing_rows,
        )
        print(f"Wrote {out_path}")
        print_positive_rate_summary(out_rows)


if __name__ == "__main__":
    main()
