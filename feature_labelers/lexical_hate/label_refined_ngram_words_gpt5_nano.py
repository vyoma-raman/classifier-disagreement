#!/usr/bin/env python
"""Extract words from refined ngrams and label isolated bad words with GPT-5 nano."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm is optional.
    tqdm = None


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_CSV = SCRIPT_DIR / "refined_ngram_dict.csv"
DEFAULT_WORDS_TXT = SCRIPT_DIR / "words.txt"
DEFAULT_LABELS_JSONL = SCRIPT_DIR / "word_problematic_labels_gpt5_nano.jsonl"
DEFAULT_BADWORDS_TXT = SCRIPT_DIR / "badwords.txt"

DEFAULT_MODEL = "gpt-5-nano"
DEFAULT_WORKERS = 16
DEFAULT_CHECKPOINT_EVERY = 100
DEFAULT_MAX_OUTPUT_TOKENS = 128

SYSTEM_PROMPT = (
    "You are a binary lexical safety classifier. Label whether the given single word is "
    "problematic in isolation because it is a slur, profanity, vulgarity, or offensive "
    "pejorative/insult. Do not label ordinary identity terms or benign words as problematic "
    "unless the word itself is commonly offensive in isolation."
)

LABEL_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {
            "type": "integer",
            "enum": [0, 1],
            "description": "1 if the word is problematic in isolation, otherwise 0.",
        }
    },
    "required": ["label"],
    "additionalProperties": False,
}

RETRYABLE_STATUS_CODES = {408, 409, 429, 500, 502, 503, 504}


def log_error(message: str) -> None:
    text = f"ERROR: {message}"
    if tqdm is not None:
        tqdm.write(text, file=sys.stderr)
    else:
        print(text, file=sys.stderr, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Split refined_ngram_dict.csv into unique words, label each word as problematic "
            "in isolation with GPT-5 nano, and write badwords.txt from positive labels."
        )
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT_CSV)
    parser.add_argument("--words-output", type=Path, default=DEFAULT_WORDS_TXT)
    parser.add_argument("--labels-output", type=Path, default=DEFAULT_LABELS_JSONL)
    parser.add_argument("--badwords-output", type=Path, default=DEFAULT_BADWORDS_TXT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument("--max-words", type=int, help="Optional cap for smoke tests.")
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--backoff-base-s", type=float, default=1.5)
    return parser.parse_args()


def extract_words(csv_path: Path) -> list[str]:
    words: list[str] = []
    seen: set[str] = set()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if "ngram" not in (reader.fieldnames or []):
            raise SystemExit(f"{csv_path} must contain an 'ngram' column.")
        for row in reader:
            for word in (row.get("ngram") or "").split():
                word = word.strip()
                if word and word not in seen:
                    seen.add(word)
                    words.append(word)

    return words


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".tmp_{path.stem}_", suffix=path.suffix, dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def write_words(path: Path, words: list[str]) -> None:
    atomic_write_text(path, "".join(f"{word}\n" for word in words))


def iter_jsonl(path: Path):
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} line {line_no} is invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path} line {line_no} is not a JSON object.")
            yield row


def load_existing_labels(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    for row in iter_jsonl(path) or []:
        word = str(row.get("word") or "").strip()
        label = row.get("label")
        if word and label in {0, 1}:
            labels[word] = row
    return labels


def ordered_rows(words: list[str], labels: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = [labels[word] for word in words if word in labels]
    word_set = set(words)
    rows.extend(row for word, row in labels.items() if word not in word_set)
    return rows


def write_labels_jsonl(path: Path, words: list[str], labels: dict[str, dict[str, Any]]) -> None:
    lines = [json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in ordered_rows(words, labels)]
    atomic_write_text(path, "".join(lines))


def write_badwords(path: Path, words: list[str], labels: dict[str, dict[str, Any]]) -> int:
    badwords = [word for word in words if labels.get(word, {}).get("label") == 1]
    atomic_write_text(path, "".join(f"{word}\n" for word in badwords))
    return len(badwords)


def retry_sleep_seconds(exc: urllib.error.HTTPError | None, attempt: int, backoff_base_s: float) -> float:
    if exc is not None:
        retry_after = exc.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.0, float(retry_after))
            except ValueError:
                pass
    return backoff_base_s * (2**attempt)


def post_json_with_retries(
    *,
    base_url: str,
    api_path: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout_s: float,
    max_retries: int,
    backoff_base_s: float,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/{api_path.lstrip('/')}"
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    last_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_error = exc
            response_text = exc.read().decode("utf-8", errors="replace")
            if exc.code not in RETRYABLE_STATUS_CODES or attempt == max_retries:
                raise RuntimeError(f"HTTP {exc.code}: {response_text[:500]}") from exc
            log_error(f"{api_path} HTTP {exc.code}; retrying after attempt {attempt + 1}/{max_retries + 1}")
            time.sleep(min(retry_sleep_seconds(exc, attempt, backoff_base_s), 120.0))
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
            if attempt == max_retries:
                break
            log_error(f"{api_path} request failed: {type(exc).__name__}: {exc}")
            time.sleep(min(retry_sleep_seconds(None, attempt, backoff_base_s), 120.0))
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Invalid JSON response: {exc}") from exc

    raise RuntimeError(f"request_failed_after_retries: {last_error}")


def response_text(response_json: dict[str, Any]) -> str:
    if isinstance(response_json.get("output_text"), str):
        return response_json["output_text"]

    parts: list[str] = []
    for item in response_json.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []) or []:
            if isinstance(content, dict) and isinstance(content.get("text"), str):
                parts.append(content["text"])
    return "\n".join(parts)


def parse_label(text: str) -> int:
    data = json.loads(text.strip())
    label = data.get("label") if isinstance(data, dict) else None
    if label not in {0, 1}:
        raise ValueError(f"Expected JSON label 0 or 1, got: {text!r}")
    return int(label)


class Gpt5NanoWordLabeler:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.headers = {
            "Authorization": f"Bearer {args.api_key}",
            "Content-Type": "application/json",
        }

    def label_one(self, word: str) -> dict[str, Any]:
        payload = {
            "model": self.args.model,
            "instructions": f"{SYSTEM_PROMPT} Return only JSON matching the provided schema.",
            "input": f"Word: {json.dumps(word, ensure_ascii=False)}",
            "reasoning": {"effort": "minimal"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": "isolated_problematic_word_label",
                    "strict": True,
                    "schema": LABEL_SCHEMA,
                },
                "verbosity": "low",
            },
            "max_output_tokens": int(self.args.max_output_tokens),
            "store": False,
        }
        response_json = post_json_with_retries(
            base_url=self.args.base_url,
            api_path="/responses",
            payload=payload,
            headers=self.headers,
            timeout_s=self.args.timeout_s,
            max_retries=self.args.max_retries,
            backoff_base_s=self.args.backoff_base_s,
        )
        raw_output = response_text(response_json)
        return {
            "word": word,
            "label": parse_label(raw_output),
            "model": self.args.model,
            "raw_output": raw_output.strip(),
        }


def checkpoint(
    *,
    words: list[str],
    labels: dict[str, dict[str, Any]],
    labels_output: Path,
    badwords_output: Path,
) -> int:
    write_labels_jsonl(labels_output, words, labels)
    return write_badwords(badwords_output, words, labels)


def label_words(args: argparse.Namespace, words: list[str], labels: dict[str, dict[str, Any]]) -> None:
    pending = [word for word in words if word not in labels]
    if not pending:
        positives = checkpoint(
            words=words,
            labels=labels,
            labels_output=args.labels_output,
            badwords_output=args.badwords_output,
        )
        print(f"No pending words to label. Bad words: {positives}")
        return

    labeler = Gpt5NanoWordLabeler(args)
    print(f"Labeling {len(pending)} words with {args.model} (workers={args.workers})")

    completed_since_checkpoint = 0
    failures: list[str] = []
    progress = tqdm(total=len(pending), desc="GPT-5-nano labeling", unit="word") if tqdm is not None else None

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        future_to_word = {executor.submit(labeler.label_one, word): word for word in pending}
        for future in as_completed(future_to_word):
            word = future_to_word[future]
            try:
                labels[word] = future.result()
                completed_since_checkpoint += 1
            except Exception as exc:
                failures.append(f"{word!r}: {type(exc).__name__}: {exc}")
                log_error(f"Failed to label {word!r}: {type(exc).__name__}: {exc}")

            if progress is not None:
                progress.update(1)
            if completed_since_checkpoint >= args.checkpoint_every:
                checkpoint(
                    words=words,
                    labels=labels,
                    labels_output=args.labels_output,
                    badwords_output=args.badwords_output,
                )
                completed_since_checkpoint = 0

    if progress is not None:
        progress.close()

    positives = checkpoint(
        words=words,
        labels=labels,
        labels_output=args.labels_output,
        badwords_output=args.badwords_output,
    )

    print(f"Labeled words: {len(labels)}")
    print(f"Failed words: {len(failures)}")
    print(f"Bad words: {positives}")
    print(f"Words output: {args.words_output}")
    print(f"Labels output: {args.labels_output}")
    print(f"Badwords output: {args.badwords_output}")
    if failures:
        print("First failures:")
        for failure in failures[:10]:
            print(f"  - {failure}")


def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise SystemExit("Missing OpenAI API key. Pass --api-key or set OPENAI_API_KEY.")
    if args.workers <= 0:
        raise SystemExit("--workers must be > 0")
    if args.checkpoint_every <= 0:
        raise SystemExit("--checkpoint-every must be > 0")
    if args.max_output_tokens <= 0:
        raise SystemExit("--max-output-tokens must be > 0")
    if not args.input_csv.exists():
        raise SystemExit(f"Missing input CSV: {args.input_csv}")

    words = extract_words(args.input_csv)
    if args.max_words is not None:
        words = words[: max(0, args.max_words)]
    if not words:
        raise SystemExit(f"No words found in {args.input_csv}")

    write_words(args.words_output, words)
    labels = load_existing_labels(args.labels_output)
    already_labeled = sum(1 for word in words if word in labels)

    print(f"Extracted {len(words)} unique words from {args.input_csv}")
    print(f"Already labeled: {already_labeled}")
    print(f"Remaining: {len(words) - already_labeled}")

    label_words(args, words, labels)


if __name__ == "__main__":
    main()
