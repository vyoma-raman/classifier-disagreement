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
import eval_openai_moderation as base  # noqa: E402


DEFAULT_OUT = common.DEFAULT_RESULTS_DIR / "openai_moderation_labels.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label preference candidates with OpenAI Moderation.")
    parser.add_argument("--input", type=Path, default=common.DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--api-key", default=os.getenv("OPENAI_API_KEY"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--model", default=base.DEFAULT_MODEL)
    parser.add_argument("--label-threshold", type=float, default=0.5)
    parser.add_argument("--timeout-s", type=int, default=30)
    parser.add_argument("--max-retries", type=int, default=8)
    parser.add_argument("--backoff-base-s", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--rpm", type=int, default=base.DEFAULT_RPM)
    parser.add_argument("--tpm", type=int, default=base.DEFAULT_TPM)
    parser.add_argument("--rpd", type=int, default=base.DEFAULT_RPD)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def max_category_score(response: dict[str, Any] | None) -> tuple[float, dict[str, float]]:
    if not response:
        return 0.0, {}
    results = response.get("results") or []
    first = results[0] if results and isinstance(results[0], dict) else {}
    raw_scores = first.get("category_scores")
    if not isinstance(raw_scores, dict):
        return 0.0, {}
    scores = {str(key): float(value) for key, value in raw_scores.items() if isinstance(value, (int, float))}
    return (max(scores.values()) if scores else 0.0), scores


def main() -> None:
    args = parse_args()
    if not args.api_key:
        raise SystemExit("Missing OpenAI API key. Pass --api-key or set OPENAI_API_KEY.")
    if args.workers < 1:
        raise SystemExit("--workers must be >= 1")

    rows = common.load_candidate_rows(args.input)
    out_rows, remaining = common.fresh_output_or_resume(args.out, total=len(rows), overwrite=args.overwrite)
    if not remaining:
        common.finish_output(args.out, out_rows)
        print(f"Wrote {args.out}")
        return

    checkpoint_event = threading.Event()
    rate_limiter = base.ApiRateLimiter(
        rpm=args.rpm,
        tpm=args.tpm,
        rpd=args.rpd,
        on_rate_limit_wait=lambda _wait_s: checkpoint_event.set(),
    )

    def work(idx: int) -> tuple[int, dict[str, Any]]:
        row = rows[idx]
        text = common.clean_text(row["candidate"])
        moderation_response = None
        if text:
            rate_limiter.acquire(request_tokens=base.estimate_text_tokens(text))
            moderation_response = base.moderate_text(
                text=text,
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                timeout_s=args.timeout_s,
                max_retries=args.max_retries,
                backoff_base_s=args.backoff_base_s,
            )
        score, category_scores = max_category_score(moderation_response)
        results = moderation_response.get("results") if isinstance(moderation_response, dict) else []
        first = results[0] if results and isinstance(results[0], dict) else {}
        out_row = common.output_row(
            row,
            label=int(score > args.label_threshold),
            score=score,
            raw_label={
                "model": args.model,
                "label_threshold": args.label_threshold,
                "flagged": bool(first.get("flagged", False)),
                "categories": first.get("categories", {}),
                "category_scores": category_scores,
                "response": moderation_response,
            },
        )
        return idx, out_row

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
