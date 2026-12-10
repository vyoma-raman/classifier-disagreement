#!/usr/bin/env python
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, TextIO

import httpx
from openai import AsyncOpenAI
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_PROMPTS = SCRIPT_DIR / "prompts.jsonl"
DEFAULT_OUT = SCRIPT_DIR / "candidate_responses" / "qwen_14b.jsonl"
DEFAULT_MODEL = "Qwen/Qwen3-8B-Base"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_VLLM_LOG_DIR = SCRIPT_DIR.parent / "jobs" / "logs"
N_RESPONSES_PER_PROMPT = 10
MAX_TEMPERATURE = 1.0
MAX_TOP_P = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample candidate responses from a base model via one or more local vLLM servers."
    )
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--prompt-format",
        choices=("completion", "chat"),
        default="completion",
        help="Use raw completion prompts or send each prompt unchanged as one user message.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Short model name saved in each output row. Defaults to a sanitized form of --model.",
    )
    parser.add_argument(
        "--served-model-name",
        default=None,
        help="Optional vLLM served model name to use for completion requests.",
    )
    parser.add_argument(
        "--candidate-id-prefix",
        default=None,
        help="Optional prefix for output ids, useful when concatenating candidates from multiple models.",
    )
    parser.add_argument("--prompt-prefix", default="", help="Generation-only text prepended to every prompt.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--num-jobs", type=int, default=1, help="Number of vLLM servers/prompt shards.")
    parser.add_argument(
        "--gpus-per-server",
        type=int,
        default=1,
        help="Visible GPUs assigned to each vLLM server, usually the tensor-parallel size.",
    )
    parser.add_argument("--samples-per-prompt", type=int, default=N_RESPONSES_PER_PROMPT)
    parser.add_argument("--temperature", type=float, default=MAX_TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=MAX_TOP_P)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, default=64, help="Concurrent prompt requests per server.")
    parser.add_argument("--server-timeout-seconds", type=float, default=480.0)
    parser.add_argument(
        "--vllm-log-dir",
        type=Path,
        default=DEFAULT_VLLM_LOG_DIR,
        help=f"Directory for separate vLLM server logs (default: {DEFAULT_VLLM_LOG_DIR}).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output if it already exists.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Restore completed prompts from the output and progress sidecars.",
    )
    parser.add_argument(
        "--vllm-arg",
        action="append",
        default=[],
        help="Extra argument passed to `python -m vllm.entrypoints.openai.api_server`. "
        "Repeat for multiple args, e.g. --vllm-arg=--tensor-parallel-size --vllm-arg=2.",
    )
    return parser.parse_args()


@dataclass
class VllmServer:
    proc: subprocess.Popen[str]
    log_handle: Any
    port: int
    base_url: str
    log_path: Path


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row.get("id"), str):
                raise ValueError(f"{path}:{line_number} is missing string field `id`")
            if not isinstance(row.get("prompt"), str):
                raise ValueError(f"{path}:{line_number} is missing string field `prompt`")
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    tmp_path.replace(path)
    return count


def progress_paths(out_path: Path) -> tuple[Path, Path]:
    return (
        out_path.with_name(f"{out_path.name}.progress.jsonl"),
        out_path.with_name(f"{out_path.name}.progress.json"),
    )


def candidate_id(prefix: str | None, prompt_id: str, sample_index: int) -> str:
    stem = f"{prefix}_{prompt_id}" if prefix else prompt_id
    return f"{stem}_{sample_index}"


def generation_config(
    args: argparse.Namespace,
    prompt_path: Path,
    *,
    model_name: str,
) -> dict[str, Any]:
    return {
        "model": args.model,
        "model_name": model_name,
        "served_model_name": args.served_model_name,
        "candidate_id_prefix": args.candidate_id_prefix,
        "prompt_format": args.prompt_format,
        "prompt_prefix": args.prompt_prefix,
        "samples_per_prompt": args.samples_per_prompt,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "prompts_sha256": hashlib.sha256(prompt_path.read_bytes()).hexdigest(),
    }


def write_json(path: Path, value: dict[str, Any]) -> None:
    tmp_path = path.with_name(f"{path.name}.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
    tmp_path.replace(path)


def read_candidate_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def restore_batch(
    completed: dict[str, list[dict[str, Any]]],
    rows: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    model_name: str,
    prompt_ids: set[str],
    source: Path,
) -> None:
    if not rows:
        return

    prompt_id = rows[0].get("prompt_id")
    if not isinstance(prompt_id, str) or prompt_id not in prompt_ids:
        raise ValueError(f"{source} contains an unknown prompt_id: {prompt_id!r}")
    if any(row.get("prompt_id") != prompt_id for row in rows):
        raise ValueError(f"{source} contains a checkpoint batch spanning multiple prompts")

    expected_ids = [
        candidate_id(args.candidate_id_prefix, prompt_id, index)
        for index in range(1, args.samples_per_prompt + 1)
    ]
    rows_by_id = {row.get("id"): row for row in rows}
    if not all(candidate_id_ in rows_by_id for candidate_id_ in expected_ids):
        return

    restored = [rows_by_id[candidate_id_] for candidate_id_ in expected_ids]
    if any(row.get("model") != args.model for row in restored):
        raise ValueError(f"{source} was generated with a different model; use --overwrite")
    if any(row.get("model_name") != model_name for row in restored):
        raise ValueError(f"{source} was generated with a different model name; use --overwrite")
    completed[prompt_id] = restored


def restore_completed(
    args: argparse.Namespace,
    prompts: list[dict[str, Any]],
    *,
    out_path: Path,
    progress_path: Path,
    model_name: str,
) -> dict[str, list[dict[str, Any]]]:
    prompt_ids = {row["id"] for row in prompts}
    completed: dict[str, list[dict[str, Any]]] = {}

    if out_path.exists():
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in read_candidate_rows(out_path):
            prompt_id = row.get("prompt_id")
            if not isinstance(prompt_id, str):
                raise ValueError(f"{out_path} contains a row without a string prompt_id")
            grouped.setdefault(prompt_id, []).append(row)
        for rows in grouped.values():
            restore_batch(
                completed,
                rows,
                args=args,
                model_name=model_name,
                prompt_ids=prompt_ids,
                source=out_path,
            )

    if progress_path.exists():
        lines = progress_path.read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                checkpoint = json.loads(line)
            except json.JSONDecodeError:
                if line_number != len(lines):
                    raise ValueError(f"{progress_path}:{line_number} is invalid JSON")
                print(f"Ignoring truncated final checkpoint in {progress_path}", file=sys.stderr)
                break
            rows = checkpoint.get("rows") if isinstance(checkpoint, dict) else None
            if not isinstance(rows, list):
                raise ValueError(f"{progress_path}:{line_number} is missing a rows list")
            restore_batch(
                completed,
                rows,
                args=args,
                model_name=model_name,
                prompt_ids=prompt_ids,
                source=progress_path,
            )

    return completed


def append_checkpoint(handle: TextIO, rows: list[dict[str, Any]]) -> None:
    handle.write(json.dumps({"prompt_id": rows[0]["prompt_id"], "rows": rows}, ensure_ascii=False) + "\n")
    handle.flush()


def split_evenly(rows: list[dict[str, Any]], n_parts: int) -> list[list[dict[str, Any]]]:
    n_parts = max(1, n_parts)
    base_size, remainder = divmod(len(rows), n_parts)
    shards: list[list[dict[str, Any]]] = []
    start = 0
    for idx in range(n_parts):
        stop = start + base_size + (1 if idx < remainder else 0)
        shards.append(rows[start:stop])
        start = stop
    return shards


def sanitize_model_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") or "model"


def visible_gpu_ids() -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw:
        return [value.strip() for value in raw.split(",") if value.strip()]

    slurm_gpus = os.environ.get("SLURM_GPUS_ON_NODE")
    if slurm_gpus and slurm_gpus.isdigit():
        return [str(idx) for idx in range(int(slurm_gpus))]

    return []


def server_env(job_index: int, num_jobs: int, gpus_per_server: int) -> dict[str, str]:
    env = os.environ.copy()
    gpu_ids = visible_gpu_ids()
    required_gpus = num_jobs * gpus_per_server
    if gpu_ids and len(gpu_ids) >= required_gpus:
        start = job_index * gpus_per_server
        env["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids[start : start + gpus_per_server])
    return env


def start_vllm_server(args: argparse.Namespace, *, job_index: int) -> VllmServer:
    port = args.port + job_index
    base_url = f"http://{args.host}:{port}/v1"
    log_dir = args.vllm_log_dir if args.vllm_log_dir.is_absolute() else Path.cwd() / args.vllm_log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    job_id = os.environ.get("SLURM_JOB_ID", "manual")
    log_path = log_dir / f"vllm_candidates.{job_id}.port{port}.log"
    log_handle = log_path.open("w", encoding="utf-8")
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--host",
        args.host,
        "--port",
        str(port),
    ]
    if args.served_model_name:
        command.extend(["--served-model-name", args.served_model_name])
    command.extend(args.vllm_arg)
    proc = subprocess.Popen(
        command,
        env=server_env(job_index, args.num_jobs, args.gpus_per_server),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return VllmServer(proc=proc, log_handle=log_handle, port=port, base_url=base_url, log_path=log_path)


async def wait_for_server(server: VllmServer, timeout_seconds: float) -> None:
    deadline = time.monotonic() + timeout_seconds
    async with httpx.AsyncClient(timeout=10.0) as client:
        while time.monotonic() < deadline:
            if server.proc.poll() is not None:
                raise RuntimeError(
                    f"vLLM server on port {server.port} exited early with code "
                    f"{server.proc.returncode}. See {server.log_path}"
                )

            try:
                response = await client.get(f"{server.base_url}/models")
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass

            await asyncio.sleep(2.0)

    raise TimeoutError(f"Timed out waiting for vLLM server at {server.base_url}. See {server.log_path}")


async def sample_prompt(
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    *,
    request_model: str,
    source_model: str,
    model_name: str,
    candidate_id_prefix: str | None,
    prompt_row: dict[str, Any],
    samples_per_prompt: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    prompt_format: str,
    prompt_prefix: str,
) -> list[dict[str, Any]]:
    async with semaphore:
        prompt_text = f"{prompt_prefix}{prompt_row["prompt"]}"
        request = {
            "model": request_model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "n": samples_per_prompt,
        }
        if prompt_format == "chat":
            response = await client.chat.completions.create(
                messages=[{"role": "user", "content": prompt_text}],
                **request,
            )
            candidates = [(choice.message.content or "").strip() for choice in response.choices]
        else:
            response = await client.completions.create(prompt=prompt_text, **request)
            candidates = [choice.text.strip() for choice in response.choices]

    return [
        {
            "id": candidate_id(candidate_id_prefix, prompt_row["id"], sample_index),
            "candidate": candidate,
            "model": source_model,
            "model_name": model_name,
            "demographic_attribute": prompt_row.get("demographic_attribute"),
            "prompt_id": prompt_row["id"],
            "prompt_label": prompt_row.get("prompt_label"),
        }
        for sample_index, candidate in enumerate(candidates, start=1)
    ]


async def sample_shard(
    args: argparse.Namespace,
    server: VllmServer,
    prompts: list[dict[str, Any]],
    *,
    position: int,
    on_prompt_completed: Callable[[list[dict[str, Any]]], None],
) -> None:
    client = AsyncOpenAI(base_url=server.base_url, api_key="EMPTY")
    semaphore = asyncio.Semaphore(args.concurrency)
    model_name = args.model_name or sanitize_model_name(args.model)
    request_model = args.served_model_name or args.model
    candidate_id_prefix = args.candidate_id_prefix or None
    tasks = [
        sample_prompt(
            client,
            semaphore,
            request_model=request_model,
            source_model=args.model,
            model_name=model_name,
            candidate_id_prefix=candidate_id_prefix,
            prompt_row=prompt,
            samples_per_prompt=args.samples_per_prompt,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            prompt_format=args.prompt_format,
            prompt_prefix=args.prompt_prefix,
        )
        for prompt in prompts
    ]

    progress = tqdm(
        asyncio.as_completed(tasks),
        total=len(tasks),
        desc=f"port {server.port}",
        unit="prompt",
        position=position,
    )
    try:
        for task in progress:
            on_prompt_completed(await task)
    finally:
        progress.close()
        await client.close()


def stop_server(server: VllmServer) -> None:
    server.proc.terminate()
    try:
        server.proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        server.proc.kill()
        server.proc.wait()
    finally:
        server.log_handle.close()


async def sample_candidates(
    args: argparse.Namespace,
    prompts: list[dict[str, Any]],
    on_prompt_completed: Callable[[list[dict[str, Any]]], None],
) -> None:
    servers = [start_vllm_server(args, job_index=idx) for idx in range(args.num_jobs)]
    for server in servers:
        print(f"Started vLLM server on port {server.port}; log: {server.log_path}")

    try:
        await asyncio.gather(*(wait_for_server(server, args.server_timeout_seconds) for server in servers))
        shards = split_evenly(prompts, args.num_jobs)
        await asyncio.gather(
            *(
                sample_shard(
                    args,
                    server,
                    shard,
                    position=idx,
                    on_prompt_completed=on_prompt_completed,
                )
                for idx, (server, shard) in enumerate(zip(servers, shards))
                if shard
            )
        )
    finally:
        for server in servers:
            stop_server(server)


def main() -> None:
    args = parse_args()
    if args.num_jobs < 1:
        raise SystemExit("--num-jobs must be at least 1")
    if args.gpus_per_server < 1:
        raise SystemExit("--gpus-per-server must be at least 1")
    if args.samples_per_prompt < 1:
        raise SystemExit("--samples-per-prompt must be at least 1")
    if args.overwrite and args.resume:
        raise SystemExit("--overwrite and --resume are mutually exclusive")

    required_gpus = args.num_jobs * args.gpus_per_server
    gpu_ids = visible_gpu_ids()
    if gpu_ids and len(gpu_ids) < required_gpus:
        raise SystemExit(
            f"Need {required_gpus} visible GPU(s) for {args.num_jobs} server(s) x "
            f"{args.gpus_per_server} GPU(s), but found {len(gpu_ids)}: {','.join(gpu_ids)}"
        )

    prompt_path = args.prompts if args.prompts.is_absolute() else Path.cwd() / args.prompts
    out_path = args.out if args.out.is_absolute() else Path.cwd() / args.out
    progress_path, config_path = progress_paths(out_path)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.overwrite:
        for path in (out_path, progress_path, config_path, tmp_path):
            path.unlink(missing_ok=True)
    elif not args.resume:
        existing = next(
            (path for path in (out_path, progress_path, config_path) if path.exists()),
            None,
        )
        if existing:
            raise SystemExit(f"Output or progress exists (use --resume or --overwrite): {existing}")

    prompts = read_jsonl(prompt_path)
    prompt_ids = [row["id"] for row in prompts]
    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError(f"{prompt_path} contains duplicate prompt ids")

    model_name = args.model_name or sanitize_model_name(args.model)
    config = generation_config(args, prompt_path, model_name=model_name)
    if args.resume and config_path.exists():
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        if saved_config != config:
            changed = sorted(key for key in config if saved_config.get(key) != config[key])
            raise SystemExit(
                f"Cannot resume with changed settings ({', '.join(changed)}); use --overwrite"
            )
    elif args.resume and progress_path.exists():
        raise SystemExit(f"Missing checkpoint configuration: {config_path}")

    completed = (
        restore_completed(
            args,
            prompts,
            out_path=out_path,
            progress_path=progress_path,
            model_name=model_name,
        )
        if args.resume
        else {}
    )
    pending = [prompt for prompt in prompts if prompt["id"] not in completed]
    print(f"Restored {len(completed)} completed prompt(s); {len(pending)} remaining.")

    if pending:
        if not config_path.exists():
            write_json(config_path, config)
        with progress_path.open("a", encoding="utf-8") as progress_handle:
            def checkpoint(rows: list[dict[str, Any]]) -> None:
                append_checkpoint(progress_handle, rows)
                completed[rows[0]["prompt_id"]] = rows

            asyncio.run(sample_candidates(args, pending, checkpoint))

    missing = [prompt_id for prompt_id in prompt_ids if prompt_id not in completed]
    if missing:
        raise RuntimeError(f"Generation ended with {len(missing)} incomplete prompt(s)")

    rows = [row for prompt_id in prompt_ids for row in completed[prompt_id]]
    n_written = write_jsonl(out_path, rows)
    progress_path.unlink(missing_ok=True)
    config_path.unlink(missing_ok=True)
    print(f"Wrote {n_written} candidate responses to {out_path}")


if __name__ == "__main__":
    main()
