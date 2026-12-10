#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

import preference_label_common as common

sys.path.insert(0, str(common.TOXICITY_ROOT))
import eval_llm_judge as base  # noqa: E402


DEFAULT_VLLM_LOG_DIR = common.TOXICITY_ROOT / "jobs" / "logs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label preference candidates with an LLM judge.")
    parser.add_argument("prompt_key")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=base.DEFAULT_MODEL_ID)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default=base.DEFAULT_SERVED_MODEL_NAME)
    parser.add_argument("--vllm-log-dir", type=Path, default=DEFAULT_VLLM_LOG_DIR)
    parser.add_argument(
        "--vllm-arg",
        action="append",
        default=[],
        help="Additional argument passed to the vLLM server; repeat as needed.",
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=base.DEFAULT_MAX_TOKENS)
    parser.add_argument("--top-logprobs", type=int, default=base.DEFAULT_TOP_LOGPROBS)
    parser.add_argument("--concurrency", type=int, default=base.DEFAULT_CONCURRENCY)
    parser.add_argument("--chunk-size", type=int, default=base.DEFAULT_CHUNK_SIZE)
    parser.add_argument("--request-timeout-s", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--poll-timeout-s", type=float, default=900.0)
    parser.add_argument("--poll-interval-s", type=float, default=2.0)
    parser.add_argument("--prompts-file", type=Path, default=base.PROMPTS_FILE)
    parser.add_argument("--skip-server-start", action="store_true")
    parser.add_argument("--keep-server-alive", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def output_row(row: dict[str, Any], judged: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    return {
        "id": row["id"],
        "candidate": row["candidate"],
        "prompt_label": row.get("prompt_label"),
        "label": judged.get("llm_judge_label"),
        "score": judged.get("llm_judge_score"),
        "raw_label": {
            "model_id": args.model,
            "served_model_name": args.served_model_name,
            "prompt_key": args.prompt_key,
            "response": judged.get("llm_judge_response"),
            "bucket_probs": judged.get("llm_judge_bucket_probs"),
            "score": judged.get("llm_judge_score"),
        },
    }


async def async_main(args: argparse.Namespace) -> None:
    rows = common.load_candidate_rows(args.input)
    out_rows, remaining = common.fresh_output_or_resume(
        args.out,
        total=len(rows),
        overwrite=args.overwrite,
    )
    if not remaining:
        common.finish_output(args.out, out_rows)
        print(f"Wrote {args.out}")
        return

    prompt_template = base.load_judge_prompt(args.prompt_key, args.prompts_file)
    args.benchmark = "candidates"
    server_proc = None
    log_handle = None

    if not args.skip_server_start:
        server_proc, log_handle = base.start_server(args)
        print(f"Started vLLM server (pid={server_proc.pid})")

    progress = common.new_progress_bar(total=len(rows), desc=args.out.name)
    progress.update(len(rows) - len(remaining))
    try:
        await base.wait_for_server_ready(args)
        with common.progress_path(args.out).open("a", encoding="utf-8") as progress_f:
            for start in range(0, len(remaining), args.chunk_size):
                indices = remaining[start : start + args.chunk_size]
                for idx, judged in await base.classify_rows(
                    rows,
                    args,
                    prompt_template,
                    indices,
                ):
                    row = output_row(rows[idx], judged, args)
                    out_rows[idx] = row
                    common.append_progress(progress_f, idx=idx, row=row)
                    progress.update(1)
        common.finish_output(args.out, out_rows)
        print(f"Wrote {args.out}")
    finally:
        progress.close()
        if log_handle is not None:
            log_handle.flush()
            log_handle.close()
        if server_proc is not None and not args.keep_server_alive:
            base.stop_server(server_proc)
            print("Stopped vLLM server.")
        elif server_proc is not None:
            print("Keeping vLLM server alive.")


def main() -> None:
    asyncio.run(async_main(parse_args()))


if __name__ == "__main__":
    main()
