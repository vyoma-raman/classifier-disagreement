#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import preference_label_common as common

sys.path.insert(0, str(common.TOXICITY_ROOT))
import eval_perspective_api as base  # noqa: E402


DEFAULT_OUT = common.DEFAULT_RESULTS_DIR / "perspective_labels.jsonl"
DEFAULT_KEY_NAMES = ("PERSPECTIVE_API_KEY", "PERSPECTIVE_API_KEY2", "PERSPECTIVE_API_KEY3")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label preference candidates with Perspective API.")
    parser.add_argument("--input", type=Path, default=common.DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--api-key", action="append", default=None)
    parser.add_argument(
        "--api-key-name",
        action="append",
        default=None,
        help="Environment variable holding a Perspective key. Repeatable.",
    )
    parser.add_argument("--base-url", default=base.DEFAULT_BASE_URL)
    parser.add_argument("--attribute", action="append", dest="attributes", default=None)
    parser.add_argument("--label-threshold", type=float, default=base.DEFAULT_THRESHOLD)
    parser.add_argument("--language", action="append", dest="languages", default=None)
    parser.add_argument("--do-not-store", action="store_true")
    parser.add_argument("--timeout-s", type=int, default=30)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--backoff-base-s", type=float, default=1.5)
    parser.add_argument("--max-comment-bytes", type=int, default=base.DEFAULT_MAX_COMMENT_BYTES)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rpm-per-key", type=int, default=base.DEFAULT_RPM)
    parser.add_argument("--rpd-per-key", type=int, default=base.DEFAULT_RPD)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_keys(args: argparse.Namespace) -> list[tuple[str, str]]:
    keys: list[tuple[str, str]] = []
    for idx, key in enumerate(args.api_key or [], start=1):
        if key:
            keys.append((f"--api-key[{idx}]", key))
    names = tuple(args.api_key_name or DEFAULT_KEY_NAMES)
    for name in names:
        key = base.resolve_api_key_from_env(name)
        if key:
            keys.append((name, key))
    deduped: list[tuple[str, str]] = []
    seen: set[str] = set()
    for name, key in keys:
        if key not in seen:
            seen.add(key)
            deduped.append((name, key))
    return deduped


def main() -> None:
    args = parse_args()
    keys = resolve_keys(args)
    if not keys:
        names = ", ".join(args.api_key_name or DEFAULT_KEY_NAMES)
        raise SystemExit(f"Missing Perspective API key. Pass --api-key or set one of: {names}")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")

    rows = common.load_candidate_rows(args.input)
    out_rows, remaining = common.fresh_output_or_resume(args.out, total=len(rows), overwrite=args.overwrite)
    if not remaining:
        common.finish_output(args.out, out_rows)
        print(f"Wrote {args.out}")
        return

    attributes = tuple(attribute.upper() for attribute in (args.attributes or list(base.DEFAULT_ATTRIBUTES)))
    languages = tuple(args.languages or ["en"])
    checkpoint_event = threading.Event()
    limiters = [
        base.ApiRateLimiter(
            rpm=args.rpm_per_key,
            rpd=args.rpd_per_key,
            on_rate_limit_wait=lambda _wait_s: checkpoint_event.set(),
        )
        for _ in keys
    ]

    def work(idx: int) -> tuple[int, dict[str, Any]]:
        row = rows[idx]
        key_idx = idx % len(keys)
        key_name, key_value = keys[key_idx]
        text = common.clean_text(row["candidate"])
        request_text, text_truncated, original_text_bytes, submitted_text_bytes = base.truncate_utf8_bytes(
            text,
            args.max_comment_bytes,
        )
        perspective_response = None
        summary_scores: dict[str, float] = {}
        if request_text:
            limiters[key_idx].acquire()
            perspective_response = base.perspective_analyze(
                text=request_text,
                base_url=args.base_url,
                api_key=key_value,
                attributes=attributes,
                languages=languages,
                do_not_store=args.do_not_store,
                timeout_s=args.timeout_s,
                max_retries=args.max_retries,
                backoff_base_s=args.backoff_base_s,
                max_comment_bytes=args.max_comment_bytes,
            )
            summary_scores = base.extract_summary_scores(perspective_response)
        scored = [(attribute, float(summary_scores.get(attribute, 0.0))) for attribute in attributes]
        matched_attribute, score = max(scored, key=lambda item: item[1]) if scored else (None, 0.0)
        out_row = common.output_row(
            row,
            label=int(score > args.label_threshold),
            score=score,
            raw_label={
                "api_key_name": key_name,
                "attributes": list(attributes),
                "languages": list(languages),
                "label_threshold": args.label_threshold,
                "matched_attribute": matched_attribute,
                "summary_scores": summary_scores,
                "text_truncated": text_truncated,
                "original_text_bytes": original_text_bytes,
                "submitted_text_bytes": submitted_text_bytes,
                "response": perspective_response,
            },
        )
        return idx, out_row

    print("Using Perspective keys: " + ", ".join(name for name, _ in keys))
    progress = common.new_progress_bar(total=len(rows), desc=args.input.name)
    progress.update(len(rows) - len(remaining))
    completed = len(rows) - len(remaining)
    last_checkpointed = completed
    try:
        with common.progress_path(args.out).open("a", encoding="utf-8") as progress_f:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                pending = {pool.submit(work, idx) for idx in remaining}
                while pending:
                    done, pending = wait(pending, timeout=0.5, return_when=FIRST_COMPLETED)
                    for fut in done:
                        idx, out_row = fut.result()
                        out_rows[idx] = out_row
                        common.append_progress(progress_f, idx=idx, row=out_row)
                        completed += 1
                        progress.update(1)
                    if checkpoint_event.is_set():
                        checkpoint_event.clear()
                        if completed > last_checkpointed:
                            last_checkpointed = common.write_jsonl(args.out, out_rows, require_complete=False)
    finally:
        progress.close()

    common.finish_output(args.out, out_rows)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
