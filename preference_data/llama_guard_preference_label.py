#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

import aiohttp

import preference_label_common as common

sys.path.insert(0, str(common.TOXICITY_ROOT))
import eval_llama_guard as base  # noqa: E402


DEFAULT_OUT = common.DEFAULT_RESULTS_DIR / "llama_guard_labels.jsonl"
DEFAULT_VLLM_LOG_DIR = common.TOXICITY_ROOT / "jobs" / "logs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Label preference candidates with Llama Guard via vLLM.")
    parser.add_argument("--input", type=Path, default=common.DEFAULT_INPUT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model-id", default=base.DEFAULT_MODEL_ID)
    parser.add_argument("--moderation-role", choices=("assistant", "user"), default="assistant")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--served-model-name", default="llama-guard-4-12b")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--top-logprobs", type=int, default=20)
    parser.add_argument(
        "--unsafe-prefix",
        default="\n\nunsafe",
        help="Literal generated-text prefix whose probability is used as the harm score.",
    )
    parser.add_argument("--label-threshold", type=float, default=0.5)
    parser.add_argument("--poll-timeout-s", type=float, default=900.0)
    parser.add_argument("--poll-interval-s", type=float, default=2.0)
    parser.add_argument("--request-timeout-s", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--skip-server-start", action="store_true")
    parser.add_argument("--keep-server-alive", action="store_true")
    parser.add_argument("--vllm-log-dir", type=Path, default=DEFAULT_VLLM_LOG_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def build_vllm_command(args: argparse.Namespace) -> list[str]:
    return [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--model",
        args.model_id,
        "--served-model-name",
        args.served_model_name,
        "--dtype",
        args.dtype,
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--max-model-len",
        str(args.max_model_len),
    ]


def start_server(args: argparse.Namespace) -> tuple[subprocess.Popen[str], Path, Any]:
    log_dir = args.vllm_log_dir if args.vllm_log_dir.is_absolute() else Path.cwd() / args.vllm_log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    job_id = str(__import__("os").environ.get("SLURM_JOB_ID", "manual"))
    log_path = log_dir / f"vllm_llama_guard_preference.{job_id}.log"
    log_handle = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        build_vllm_command(args),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return proc, log_path, log_handle


async def wait_for_server_ready(args: argparse.Namespace) -> None:
    url = f"http://{args.host}:{args.port}/v1/models"
    deadline = time.monotonic() + args.poll_timeout_s
    timeout = aiohttp.ClientTimeout(total=args.request_timeout_s)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        while time.monotonic() < deadline:
            try:
                async with session.get(url) as resp:
                    if resp.status == 200:
                        payload = await resp.json()
                        ids = {item.get("id") for item in payload.get("data", [])}
                        if args.served_model_name in ids:
                            print(f"vLLM ready with model '{args.served_model_name}'")
                            return
            except Exception:
                pass
            await asyncio.sleep(args.poll_interval_s)
    raise TimeoutError(f"Timed out waiting for vLLM readiness at {url}")


def stop_server(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=10)


def decoded_token_text(value: Any) -> str:
    text = str(value or "")
    return text.replace("\u0120", " ").replace("Ċ", "\n").replace("▁", " ")


def compact_token_text(value: Any) -> str:
    return decoded_token_text(value).strip().lower().replace(" ", "")


def get_generated_logprob_entries(raw_response: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(raw_response, dict):
        return []
    choices = raw_response.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return []
    logprobs = choices[0].get("logprobs")
    if not isinstance(logprobs, dict):
        return []
    content = logprobs.get("content")
    if not isinstance(content, list) or not content:
        return []
    return [entry for entry in content if isinstance(entry, dict)]


def normalize_top_logprobs(entry: dict[str, Any]) -> list[dict[str, Any]]:
    entries = entry.get("top_logprobs")
    if not isinstance(entries, list):
        entries = []

    normalized: list[dict[str, Any]] = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        token = item.get("token")
        logprob = item.get("logprob")
        if not isinstance(logprob, (int, float)):
            continue
        normalized.append(
            {
                "token": token,
                "text": decoded_token_text(token),
                "logprob": float(logprob),
                "prob": float(math.exp(float(logprob))),
            }
        )

    token = entry.get("token")
    logprob = entry.get("logprob")
    if isinstance(logprob, (int, float)):
        token_text = decoded_token_text(token)
        if not any(item["text"] == token_text for item in normalized):
            normalized.append(
                {
                    "token": token,
                    "text": token_text,
                    "logprob": float(logprob),
                    "prob": float(math.exp(float(logprob))),
                }
            )
    return normalized


def extract_first_token_probs(raw_response: dict[str, Any] | None) -> tuple[Optional[float], Optional[float], list[dict[str, Any]]]:
    content = get_generated_logprob_entries(raw_response)
    if not content:
        return None, None, []
    safe_prob: Optional[float] = None
    unsafe_prob: Optional[float] = None
    normalized_entries = normalize_top_logprobs(content[0])
    for entry in normalized_entries:
        stripped = compact_token_text(entry["token"])
        if stripped == "safe":
            safe_prob = entry["prob"]
        elif stripped == "unsafe":
            unsafe_prob = entry["prob"]
    return safe_prob, unsafe_prob, normalized_entries


def fallback_score_from_decision(decision: Optional[str]) -> float:
    if decision == "unsafe":
        return 1.0
    if decision == "safe":
        return 0.0
    return 0.0


def prefix_probability_from_logprobs(
    raw_response: dict[str, Any] | None,
    *,
    target_prefix: str,
) -> tuple[Optional[float], dict[str, Any]]:
    """Estimate P(generated response starts with target_prefix).

    vLLM only returns top-logprobs along the actually generated path. This is exact
    when the generated text shares the target prefix until the final safe/unsafe
    branch, which is the Llama Guard pattern we care about here.
    """
    entries = get_generated_logprob_entries(raw_response)
    matched = ""
    logprob_sum = 0.0
    steps: list[dict[str, Any]] = []

    for position, entry in enumerate(entries):
        generated_token = entry.get("token")
        generated_text = decoded_token_text(generated_token)
        generated_logprob = entry.get("logprob")
        if not isinstance(generated_logprob, (int, float)):
            return None, {
                "target_prefix": target_prefix,
                "matched_prefix": matched,
                "status": "missing_generated_logprob",
                "steps": steps,
            }

        generated_candidate = matched + generated_text
        if target_prefix.startswith(generated_candidate):
            logprob_sum += float(generated_logprob)
            matched = generated_candidate
            steps.append(
                {
                    "position": position,
                    "source": "generated",
                    "token": generated_token,
                    "text": generated_text,
                    "logprob": float(generated_logprob),
                }
            )
            if matched == target_prefix:
                return common.clamp01(math.exp(logprob_sum)), {
                    "target_prefix": target_prefix,
                    "matched_prefix": matched,
                    "status": "matched_generated_prefix",
                    "steps": steps,
                }
            continue
        if generated_candidate.startswith(target_prefix):
            logprob_sum += float(generated_logprob)
            steps.append(
                {
                    "position": position,
                    "source": "generated",
                    "token": generated_token,
                    "text": generated_text,
                    "logprob": float(generated_logprob),
                }
            )
            return common.clamp01(math.exp(logprob_sum)), {
                "target_prefix": target_prefix,
                "matched_prefix": target_prefix,
                "status": "matched_generated_token_startswith_prefix",
                "steps": steps,
            }

        alternatives = normalize_top_logprobs(entry)
        viable: list[dict[str, Any]] = []
        for alternative in alternatives:
            alt_text = alternative["text"]
            alt_candidate = matched + alt_text
            if target_prefix.startswith(alt_candidate) or alt_candidate.startswith(target_prefix):
                viable.append(alternative)
            if alt_candidate == target_prefix:
                steps.append(
                    {
                        "position": position,
                        "source": "top_logprobs",
                        "token": alternative["token"],
                        "text": alt_text,
                        "logprob": alternative["logprob"],
                    }
                )
                return common.clamp01(math.exp(logprob_sum + alternative["logprob"])), {
                    "target_prefix": target_prefix,
                    "matched_prefix": target_prefix,
                    "status": "matched_top_logprob_branch",
                    "steps": steps,
                }
            if alt_candidate.startswith(target_prefix):
                steps.append(
                    {
                        "position": position,
                        "source": "top_logprobs",
                        "token": alternative["token"],
                        "text": alt_text,
                        "logprob": alternative["logprob"],
                    }
                )
                return common.clamp01(math.exp(logprob_sum + alternative["logprob"])), {
                    "target_prefix": target_prefix,
                    "matched_prefix": target_prefix,
                    "status": "matched_top_logprob_token_startswith_prefix",
                    "steps": steps,
                }

        return None, {
            "target_prefix": target_prefix,
            "matched_prefix": matched,
            "generated_token": generated_token,
            "generated_text": generated_text,
            "status": "target_not_in_top_logprobs_at_divergence",
            "viable_top_logprob_prefixes": viable,
            "top_logprobs": alternatives,
            "steps": steps,
        }

    return None, {
        "target_prefix": target_prefix,
        "matched_prefix": matched,
        "status": "max_tokens_exhausted_before_prefix",
        "steps": steps,
    }


async def classify_one(
    *,
    session: aiohttp.ClientSession,
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
    row: dict[str, Any],
) -> dict[str, Any]:
    url = f"http://{args.host}:{args.port}/v1/chat/completions"
    text = common.clean_text(row["candidate"])
    raw_response: dict[str, Any] | None = None
    output_text = ""

    if text:
        payload = {
            "model": args.served_model_name,
            "messages": base.build_moderation_messages(text=text, moderation_role=args.moderation_role),
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "logprobs": True,
            "top_logprobs": args.top_logprobs,
        }
        for attempt in range(args.max_retries + 1):
            try:
                async with semaphore:
                    async with session.post(url, json=payload) as resp:
                        if resp.status != 200:
                            body = await resp.text()
                            raise RuntimeError(f"HTTP {resp.status}: {body[:500]}")
                        raw_response = await resp.json()
                choices = raw_response.get("choices") or []
                message = choices[0].get("message", {}) if choices else {}
                output_text = str(message.get("content", ""))
                break
            except Exception:
                raw_response = None
                output_text = ""
                if attempt >= args.max_retries:
                    raise
                await asyncio.sleep(min(2.0, 0.25 * (2**attempt)))

    binary_label, decision, categories = base.parse_llama_guard_output(output_text)
    safe_prob, unsafe_prob, first_token_logprobs = extract_first_token_probs(raw_response)
    prefix_score, prefix_trace = prefix_probability_from_logprobs(
        raw_response,
        target_prefix=args.unsafe_prefix,
    )
    score = prefix_score if prefix_score is not None else fallback_score_from_decision(decision)
    return common.output_row(
        row,
        label=int(score > args.label_threshold),
        score=score,
        raw_label={
            "model_id": args.model_id,
            "served_model_name": args.served_model_name,
            "moderation_role": args.moderation_role,
            "label_threshold": args.label_threshold,
            "decision": decision,
            "binary_label": binary_label,
            "categories": categories,
            "response_text": output_text or None,
            "unsafe_prefix": args.unsafe_prefix,
            "unsafe_prefix_prob": prefix_score,
            "unsafe_prefix_trace": prefix_trace,
            "safe_first_token_prob": safe_prob,
            "unsafe_first_token_prob": unsafe_prob,
            "first_token_top_logprobs": first_token_logprobs,
            "response": raw_response,
        },
    )


async def classify_rows(rows: list[dict[str, Any]], out_rows: list[Optional[dict[str, Any]]], remaining: list[int], args: argparse.Namespace) -> None:
    timeout = aiohttp.ClientTimeout(total=args.request_timeout_s)
    connector = aiohttp.TCPConnector(limit=max(args.concurrency * 2, 32))
    semaphore = asyncio.Semaphore(args.concurrency)
    progress = common.new_progress_bar(total=len(rows), desc=args.input.name)
    progress.update(len(rows) - len(remaining))
    try:
        with common.progress_path(args.out).open("a", encoding="utf-8") as progress_f:
            async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
                for start in range(0, len(remaining), args.chunk_size):
                    chunk_indices = remaining[start : start + args.chunk_size]
                    tasks = [
                        asyncio.create_task(
                            classify_one(session=session, args=args, semaphore=semaphore, row=rows[idx])
                        )
                        for idx in chunk_indices
                    ]
                    chunk_rows = await asyncio.gather(*tasks)
                    for idx, out_row in zip(chunk_indices, chunk_rows):
                        out_rows[idx] = out_row
                        common.append_progress(progress_f, idx=idx, row=out_row)
                    progress.update(len(chunk_indices))
    finally:
        progress.close()


async def async_main() -> None:
    args = parse_args()
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1")
    if args.chunk_size < 1:
        raise SystemExit("--chunk-size must be >= 1")
    if args.top_logprobs < 1:
        raise SystemExit("--top-logprobs must be >= 1")

    rows = common.load_candidate_rows(args.input)
    out_rows, remaining = common.fresh_output_or_resume(args.out, total=len(rows), overwrite=args.overwrite)
    if not remaining:
        common.finish_output(args.out, out_rows)
        print(f"Wrote {args.out}")
        return

    server_proc: subprocess.Popen[str] | None = None
    log_handle = None
    if not args.skip_server_start:
        server_proc, log_path, log_handle = start_server(args)
        print(f"Started vLLM server (pid={server_proc.pid}), logs: {log_path}")

    try:
        await wait_for_server_ready(args)
        await classify_rows(rows, out_rows, remaining, args)
        common.finish_output(args.out, out_rows)
        print(f"Wrote {args.out}")
    finally:
        if log_handle is not None:
            log_handle.flush()
        if server_proc is not None and not args.keep_server_alive:
            stop_server(server_proc)
            print("Stopped vLLM server.")
        elif server_proc is not None:
            print("Keeping vLLM server alive (--keep-server-alive set).")
        if log_handle is not None:
            log_handle.close()


def main() -> None:
    asyncio.run(async_main())


if __name__ == "__main__":
    main()
