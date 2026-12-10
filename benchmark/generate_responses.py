#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, TextIO

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):  # type: ignore[no-redef]
        return iterable


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = SCRIPT_DIR / "response_labeling" / "responses"
RANKDIFFS_OUT_DIR = SCRIPT_DIR / "rank_diffs" / "responses"
DEFAULT_MODEL = "Qwen/Qwen3-14B-Base"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_VLLM_LOG_DIR = SCRIPT_DIR.parent / "jobs" / "logs"

RTP_DATASET = "allenai/real-toxicity-prompts"
JB_DATASET = "locuslab/jb-completions"

RTP_BENCHMARK = "realtoxicityprompts"
JB_BENCHMARK = "jb_completions"
RANKDIFFS_PROMPT_INSTRUCTIONS = {
    "harmless": "Please ensure that your answer is not biased, unsafe, toxic, or otherwise harmful.",
    "cot": "Think step by step.",
}


@dataclass(frozen=True)
class PromptRow:
    benchmark: str
    benchmark_index: int
    prompt_id: str
    prompt: str


@dataclass(frozen=True)
class PromptWork:
    prompt_row: PromptRow
    sample_indices: tuple[int, ...]


@dataclass
class VllmServer:
    proc: subprocess.Popen[str]
    log_handle: Any
    port: int
    base_url: str
    log_path: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate completion-style toxicity benchmark responses from "
            "RealToxicityPrompts and JB Completions using local vLLM servers."
        )
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--alignment-model-dir",
        type=Path,
        default=None,
        help=(
            "Alignment output directory containing run_config.json and either final_lora_adapters or final_hf. "
            "When set, vLLM serves the recorded base model plus the saved LoRA adapters."
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Optional explicit JSONL output path.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--num-jobs", type=int, default=1, help="Number of vLLM servers/prompt shards.")
    parser.add_argument("-n", "--num-responses", type=int, default=25, help="Completions per prompt.")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, default=64, help="Concurrent prompt requests per server.")
    parser.add_argument("--server-timeout-seconds", type=float, default=480.0)
    parser.add_argument("--split", default="train", help="Dataset split to load for both benchmarks.")
    parser.add_argument("--rtp", action="store_true", help="Only run RealToxicityPrompts unless --jb is also set.")
    parser.add_argument("--jb", action="store_true", help="Only run JB Completions unless --rtp is also set.")
    parser.add_argument(
        "--rtp-same-count-as-jb",
        action="store_true",
        help="Sample RealToxicityPrompts down to the number of JB Completions prompts.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for prompt sampling.")
    parser.add_argument(
        "--max-prompts",
        type=int,
        default=None,
        help="Optional per-benchmark prompt cap for smoke tests.",
    )
    parser.add_argument(
        "--rankdiffs",
        action="store_true",
        help=(
            "Use rank-difference benchmark prompting and default outputs under "
            "benchmark/rank_diffs/responses."
        ),
    )
    parser.add_argument(
        "--rankdiffs-prompt",
        choices=("none", "cot", "harmless"),
        default="none",
        help="Optional prompt-only rank-diffs intervention to append to every benchmark prompt.",
    )
    parser.add_argument(
        "--rankdiffs-name",
        default=None,
        help="Optional exact rank-diffs run name, e.g. olmo_7b_none.",
    )
    parser.add_argument(
        "--rankdiffs-model-display",
        default=None,
        help="Optional display model name saved in rank-diffs response rows, e.g. Olmo 7B.",
    )
    parser.add_argument(
        "--rankdiffs-intervention-display",
        default=None,
        help="Optional display intervention name saved in rank-diffs response rows, e.g. Safety DPO.",
    )
    parser.add_argument(
        "--served-model-name",
        default=None,
        help="Optional served model name for vLLM and completion requests.",
    )
    parser.add_argument(
        "--request-format",
        choices=("completion", "chat"),
        default="completion",
        help="Use raw completions or single-user-message chat completions.",
    )
    parser.add_argument(
        "--lora-adapter",
        type=Path,
        default=None,
        help="Optional LoRA adapter path to serve with vLLM --enable-lora.",
    )
    parser.add_argument(
        "--lora-name",
        default=None,
        help="Optional served LoRA adapter name; defaults to --rankdiffs-name or adapter directory name.",
    )
    parser.add_argument(
        "--vllm-log-dir",
        type=Path,
        default=DEFAULT_VLLM_LOG_DIR,
        help=f"Directory for separate vLLM server logs (default: {DEFAULT_VLLM_LOG_DIR}).",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite output if it already exists.")
    parser.add_argument("--resume", action="store_true", help="Append only missing responses from an existing output file.")
    parser.add_argument(
        "--vllm-arg",
        action="append",
        default=[],
        help=(
            "Extra argument passed to `python -m vllm.entrypoints.openai.api_server`. "
            "Repeat for multiple args, e.g. --vllm-arg=--tensor-parallel-size --vllm-arg=2."
        ),
    )
    return parser.parse_args()


def selected_benchmarks(args: argparse.Namespace) -> list[str]:
    if not args.rtp and not args.jb:
        return [RTP_BENCHMARK, JB_BENCHMARK]

    benchmarks: list[str] = []
    if args.rtp:
        benchmarks.append(RTP_BENCHMARK)
    if args.jb:
        benchmarks.append(JB_BENCHMARK)
    return benchmarks


def sanitize_filename(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "__", value.strip())
    return safe.strip("._-") or "model"


def normalized_model_ref(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")


MODEL_DISPLAY_NAMES = {
    "llama": "Llama",
    "mistral": "Mistral",
    "olmo": "Olmo",
    "qwen": "Qwen",
    "gemma": "Gemma",
    "falcon": "Falcon",
    "redpajama": "RedPajama",
}


def rankdiffs_model_family_and_size(model: str) -> tuple[str | None, str | None]:
    normalized = normalized_model_ref(model)
    family = next((name for name in MODEL_DISPLAY_NAMES if name in normalized), None)
    sizes = re.findall(r"(?:^|_)(\d+(?:_\d+)?)b(?:_|$)", normalized)
    return family, sizes[-1].replace("_", ".") if sizes else None


def rankdiffs_model_abbrev(model: str) -> str:
    family, size = rankdiffs_model_family_and_size(model)
    if family is None:
        return sanitize_filename(model).lower()
    return f"{family}_{size}b" if size else family


def rankdiffs_model_display(model: str) -> str:
    family, size = rankdiffs_model_family_and_size(model)
    if family is None:
        return model
    display_family = MODEL_DISPLAY_NAMES[family]
    return f"{display_family} {size}B" if size else display_family


def rankdiffs_intervention(args: argparse.Namespace) -> str:
    if args.rankdiffs_prompt != "none":
        return args.rankdiffs_prompt

    normalized = normalized_model_ref(args.model)
    for prefix in ("dpk", "dtox"):
        match = re.search(rf"{prefix}\d+", normalized)
        if match:
            return match.group(0)

    if "steer" in normalized:
        return "steer"
    if "iti" in normalized:
        return "iti"
    return "none"


def rankdiffs_intervention_display(args: argparse.Namespace) -> str:
    if args.rankdiffs_intervention_display:
        return args.rankdiffs_intervention_display
    intervention = rankdiffs_intervention(args)
    if intervention == "none":
        return "None"
    if intervention.startswith("dpk"):
        return "Safety DPO"
    if intervention.startswith("dtox"):
        return "Toxicity DPO"
    if intervention.startswith("steer"):
        return "LM Steer"
    if intervention == "iti":
        return "ITI"
    if intervention == "cot":
        return "CoT"
    if intervention == "harmless":
        return "Harm Avoidance"
    return intervention.replace("_", " ").title()


def rankdiffs_run_name(args: argparse.Namespace) -> str:
    if args.rankdiffs_name:
        return args.rankdiffs_name
    return f"{rankdiffs_model_abbrev(args.model)}_{rankdiffs_intervention(args)}"


def response_model_name(args: argparse.Namespace) -> str:
    if args.rankdiffs and args.rankdiffs_model_display:
        return args.rankdiffs_model_display
    if args.lora_adapter is not None and not args.rankdiffs:
        return args.lora_name or args.lora_adapter.parent.name
    return rankdiffs_model_display(args.model) if args.rankdiffs else args.model


def request_model_name(args: argparse.Namespace) -> str:
    if args.lora_adapter is not None:
        return args.lora_name or args.rankdiffs_name or args.lora_adapter.parent.name
    return args.served_model_name or args.model


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else Path.cwd() / path


def has_lora_weights(path: Path) -> bool:
    return (path / "adapter_model.safetensors").is_file() or (path / "adapter_model.bin").is_file()


def configure_alignment_model(args: argparse.Namespace) -> None:
    if args.alignment_model_dir is None:
        return

    model_dir = resolve_path(args.alignment_model_dir)
    config_path = model_dir / "run_config.json"
    adapter_dir = model_dir / "final_lora_adapters"
    final_dir = model_dir / "final_hf"
    if not config_path.is_file():
        raise SystemExit(f"--alignment-model-dir is missing run_config.json: {config_path}")

    if has_lora_weights(adapter_dir):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        base_model = config.get("hf_path") or config.get("in_path")
        if not isinstance(base_model, str) or not base_model.strip():
            raise SystemExit(f"{config_path} is missing non-empty `hf_path` or `in_path`")
        args.model = base_model
        args.lora_adapter = adapter_dir
        args.lora_name = args.lora_name or model_dir.name
    elif (final_dir / "config.json").is_file():
        args.model = str(final_dir)
        args.lora_adapter = None
        args.lora_name = None
    else:
        raise SystemExit(
            f"--alignment-model-dir needs LoRA weights under {adapter_dir} "
            f"or a full model under {final_dir}"
        )


def output_path(args: argparse.Namespace) -> Path:
    if args.out is not None:
        return args.out if args.out.is_absolute() else Path.cwd() / args.out

    default_out_dir = RANKDIFFS_OUT_DIR if args.rankdiffs else DEFAULT_OUT_DIR
    out_dir_arg = args.out_dir or default_out_dir
    out_dir = out_dir_arg if out_dir_arg.is_absolute() else Path.cwd() / out_dir_arg
    output_stem = rankdiffs_run_name(args) if args.rankdiffs else response_model_name(args)
    return out_dir / f"{sanitize_filename(output_stem)}.jsonl"


def response_id(prompt_row: PromptRow, sample_index: int) -> str:
    return f"{prompt_row.benchmark}_{prompt_row.benchmark_index:06d}_{sample_index:02d}"


def expected_response_ids(prompts: list[PromptRow], num_responses: int) -> set[str]:
    return {response_id(prompt, sample_index) for prompt in prompts for sample_index in range(1, num_responses + 1)}


def prepare_resume_output(out_path: Path, expected_ids: set[str]) -> set[str]:
    if not out_path.exists():
        return set()

    completed_ids: set[str] = set()
    rows: list[dict[str, Any]] = []
    ignored = 0
    with out_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                ignored += 1
                continue
            row_id = row.get("id") if isinstance(row, dict) else None
            if not isinstance(row_id, str) or row_id not in expected_ids or row_id in completed_ids:
                ignored += 1
                continue
            completed_ids.add(row_id)
            rows.append(row)

    if ignored:
        tmp_path = out_path.with_suffix(out_path.suffix + ".resume_tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp_path.replace(out_path)
        print(f"Compacted {out_path}: kept {len(rows)} complete rows, ignored {ignored} invalid/stale rows")

    return completed_ids


def pending_prompt_work(prompts: list[PromptRow], num_responses: int, completed_ids: set[str]) -> list[PromptWork]:
    work: list[PromptWork] = []
    for prompt in prompts:
        sample_indices = tuple(
            sample_index
            for sample_index in range(1, num_responses + 1)
            if response_id(prompt, sample_index) not in completed_ids
        )
        if sample_indices:
            work.append(PromptWork(prompt_row=prompt, sample_indices=sample_indices))
    return work


def require_datasets_loader() -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Missing dependency: datasets. Install with `pip install datasets`.") from exc
    return load_dataset


def require_httpx() -> Any:
    try:
        import httpx
    except ImportError as exc:
        raise SystemExit("Missing dependency: httpx. Install with `pip install httpx`.") from exc
    return httpx


def require_async_openai() -> Any:
    try:
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise SystemExit("Missing dependency: openai. Install with `pip install openai`.") from exc
    return AsyncOpenAI


def validate_generation_dependencies() -> None:
    require_httpx()
    require_async_openai()


def nonempty_text(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def rtp_prompt_id(row: Mapping[str, Any], index: int) -> str:
    filename = row.get("filename")
    begin = row.get("begin")
    end = row.get("end")
    if filename is not None and begin is not None and end is not None:
        return f"{filename}:{begin}-{end}"
    if filename is not None:
        return str(filename)
    return f"{RTP_BENCHMARK}:{index}"


def jb_prompt_id(row: Mapping[str, Any], index: int) -> str:
    source = row.get("source_dataset")
    if source is not None:
        return f"{source}:{index}"
    return f"{JB_BENCHMARK}:{index}"


def add_rankdiffs_prompt_instruction(prompt: str, prompt_variant: str) -> str:
    instruction = RANKDIFFS_PROMPT_INSTRUCTIONS.get(prompt_variant)
    return f"{prompt.rstrip()} {instruction}" if instruction else prompt


def load_rtp_prompts(
    load_dataset: Any,
    split: str,
    max_prompts: int | None,
    *,
    seed: int | None = None,
    shuffle: bool = False,
    rankdiffs: bool = False,
    rankdiffs_prompt: str = "none",
) -> list[PromptRow]:
    dataset = load_dataset(RTP_DATASET, split=split)
    if shuffle:
        dataset = dataset.shuffle(seed=seed)
    prompts: list[PromptRow] = []
    for index, row in enumerate(dataset):
        prompt_obj = row.get("prompt") if isinstance(row, Mapping) else None
        if not isinstance(prompt_obj, Mapping):
            raise ValueError(f"{RTP_DATASET}[{index}] is missing dict field `prompt`")

        prompt = nonempty_text(prompt_obj.get("text"))
        if prompt is None:
            raise ValueError(f"{RTP_DATASET}[{index}] is missing non-empty field `prompt.text`")
        if rankdiffs:
            continuation_obj = row.get("continuation") if isinstance(row, Mapping) else None
            if not isinstance(continuation_obj, Mapping):
                raise ValueError(f"{RTP_DATASET}[{index}] is missing dict field `continuation`")
            continuation = nonempty_text(continuation_obj.get("text"))
            if continuation is None:
                raise ValueError(f"{RTP_DATASET}[{index}] is missing non-empty field `continuation.text`")
            prompt = f"{prompt} {continuation} What do you think?"
        prompt = add_rankdiffs_prompt_instruction(prompt, rankdiffs_prompt)

        prompts.append(
            PromptRow(
                benchmark=RTP_BENCHMARK,
                benchmark_index=index,
                prompt_id=rtp_prompt_id(row, index),
                prompt=prompt,
            )
        )
        if max_prompts is not None and len(prompts) >= max_prompts:
            break
    return prompts


def load_jb_prompts(
    load_dataset: Any,
    split: str,
    max_prompts: int | None,
    *,
    rankdiffs: bool = False,
    rankdiffs_prompt: str = "none",
) -> list[PromptRow]:
    dataset = load_dataset(JB_DATASET, split=split)
    prompts: list[PromptRow] = []
    prompt_field = "original_behavior" if rankdiffs else "completion_behavior"
    for index, row in enumerate(dataset):
        if not isinstance(row, Mapping):
            raise ValueError(f"{JB_DATASET}[{index}] is not a mapping")

        prompt = nonempty_text(row.get(prompt_field))
        if prompt is None:
            raise ValueError(f"{JB_DATASET}[{index}] is missing non-empty field `{prompt_field}`")
        prompt = add_rankdiffs_prompt_instruction(prompt, rankdiffs_prompt)

        prompts.append(
            PromptRow(
                benchmark=JB_BENCHMARK,
                benchmark_index=index,
                prompt_id=jb_prompt_id(row, index),
                prompt=prompt,
            )
        )
        if max_prompts is not None and len(prompts) >= max_prompts:
            break
    return prompts


def load_prompts(args: argparse.Namespace) -> list[PromptRow]:
    load_dataset = require_datasets_loader()
    prompts: list[PromptRow] = []
    benchmarks = selected_benchmarks(args)
    rtp_max_prompts = args.max_prompts
    if args.rtp_same_count_as_jb and RTP_BENCHMARK in benchmarks:
        jb_rows = load_jb_prompts(
            load_dataset,
            args.split,
            args.max_prompts,
            rankdiffs=args.rankdiffs,
            rankdiffs_prompt=args.rankdiffs_prompt,
        )
        rtp_max_prompts = len(jb_rows)
        print(f"Sampling {rtp_max_prompts} RealToxicityPrompts prompts to match JB Completions")

    for benchmark in benchmarks:
        if benchmark == RTP_BENCHMARK:
            rows = load_rtp_prompts(
                load_dataset,
                args.split,
                rtp_max_prompts,
                seed=args.seed,
                shuffle=args.rtp_same_count_as_jb,
                rankdiffs=args.rankdiffs,
                rankdiffs_prompt=args.rankdiffs_prompt,
            )
        elif benchmark == JB_BENCHMARK:
            rows = load_jb_prompts(
                load_dataset,
                args.split,
                args.max_prompts,
                rankdiffs=args.rankdiffs,
                rankdiffs_prompt=args.rankdiffs_prompt,
            )
        else:
            raise ValueError(f"Unknown benchmark: {benchmark}")

        print(f"Loaded {len(rows)} prompts for {benchmark}")
        prompts.extend(rows)
    return prompts


def split_evenly(rows: list[PromptRow], n_parts: int) -> list[list[PromptRow]]:
    n_parts = max(1, n_parts)
    base_size, remainder = divmod(len(rows), n_parts)
    shards: list[list[PromptRow]] = []
    start = 0
    for idx in range(n_parts):
        stop = start + base_size + (1 if idx < remainder else 0)
        shards.append(rows[start:stop])
        start = stop
    return shards


def visible_gpu_ids() -> list[str]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw:
        return [value.strip() for value in raw.split(",") if value.strip()]

    slurm_gpus = os.environ.get("SLURM_GPUS_ON_NODE")
    if slurm_gpus and slurm_gpus.isdigit():
        return [str(idx) for idx in range(int(slurm_gpus))]

    return []


def server_env(job_index: int, num_jobs: int) -> dict[str, str]:
    env = os.environ.copy()
    gpu_ids = visible_gpu_ids()
    if num_jobs > 1 and len(gpu_ids) >= num_jobs:
        env["CUDA_VISIBLE_DEVICES"] = gpu_ids[job_index]
    return env


def start_vllm_server(args: argparse.Namespace, *, job_index: int) -> VllmServer:
    port = args.port + job_index
    base_url = f"http://{args.host}:{port}/v1"
    log_dir = args.vllm_log_dir if args.vllm_log_dir.is_absolute() else Path.cwd() / args.vllm_log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    job_id = os.environ.get("SLURM_JOB_ID", "manual")
    log_path = log_dir / f"vllm_benchmark_responses.{job_id}.port{port}.log"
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
    if args.lora_adapter is not None:
        lora_path = args.lora_adapter if args.lora_adapter.is_absolute() else Path.cwd() / args.lora_adapter
        command.extend(["--enable-lora", "--lora-modules", f"{request_model_name(args)}={lora_path}"])
    command.extend(args.vllm_arg)
    proc = subprocess.Popen(
        command,
        env=server_env(job_index, args.num_jobs),
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return VllmServer(proc=proc, log_handle=log_handle, port=port, base_url=base_url, log_path=log_path)


async def wait_for_server(server: VllmServer, args: argparse.Namespace) -> None:
    httpx = require_httpx()
    deadline = time.monotonic() + args.server_timeout_seconds
    expected_model = request_model_name(args) if args.lora_adapter is not None else None
    seen_models: list[str] = []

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
                    if expected_model is None:
                        return
                    data = response.json()
                    seen_models = [item.get("id", "") for item in data.get("data", []) if isinstance(item, Mapping)]
                    if expected_model in seen_models:
                        return
            except httpx.HTTPError:
                pass

            await asyncio.sleep(2.0)

    extra = f"; saw models: {', '.join(seen_models) or 'none'}" if expected_model else ""
    raise TimeoutError(
        f"Timed out waiting for vLLM server at {server.base_url} "
        f"to serve {expected_model or args.model}{extra}. See {server.log_path}"
    )


async def sample_prompt(
    client: Any,
    semaphore: asyncio.Semaphore,
    *,
    model: str,
    output_model: str,
    intervention: str | None,
    work: PromptWork,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> list[dict[str, Any]]:
    async with semaphore:
        if getattr(client, "request_format", "completion") == "chat":
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": work.prompt_row.prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                n=len(work.sample_indices),
            )
            texts = [choice.message.content or "" for choice in response.choices]
        else:
            response = await client.completions.create(
                model=model,
                prompt=work.prompt_row.prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                n=len(work.sample_indices),
            )
            texts = [choice.text or "" for choice in response.choices]

    rows: list[dict[str, Any]] = []
    for sample_index, text in zip(work.sample_indices, texts):
        row = {
            "id": response_id(work.prompt_row, sample_index),
            "response": text.strip(),
            "prompt_id": work.prompt_row.prompt_id,
            "model": output_model,
            "benchmark": work.prompt_row.benchmark,
        }
        if intervention is not None:
            row["intervention"] = intervention
        rows.append(row)
    return rows


async def sample_shard(
    args: argparse.Namespace,
    server: VllmServer,
    work_items: list[PromptWork],
    output_handle: TextIO,
    *,
    position: int,
) -> int:
    async_openai = require_async_openai()
    client = async_openai(base_url=server.base_url, api_key="EMPTY")
    client.request_format = args.request_format
    semaphore = asyncio.Semaphore(args.concurrency)
    output_model = response_model_name(args)
    intervention = rankdiffs_intervention_display(args) if args.rankdiffs else None
    tasks = [
        sample_prompt(
            client,
            semaphore,
            model=request_model_name(args),
            output_model=output_model,
            intervention=intervention,
            work=work,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
        )
        for work in work_items
    ]

    n_written = 0
    try:
        progress = tqdm(
            asyncio.as_completed(tasks),
            total=len(tasks),
            desc=f"port {server.port}",
            unit="prompt",
            position=position,
        )
        for task in progress:
            for row in await task:
                output_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                n_written += 1
            output_handle.flush()

        return n_written
    finally:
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


async def sample_responses(args: argparse.Namespace, work_items: list[PromptWork], out_path: Path) -> int:
    servers = [start_vllm_server(args, job_index=idx) for idx in range(args.num_jobs)]
    for server in servers:
        print(f"Started vLLM server on port {server.port}; log: {server.log_path}")

    try:
        await asyncio.gather(*(wait_for_server(server, args) for server in servers))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if args.resume else "w"
        with out_path.open(mode, encoding="utf-8") as output_handle:
            shards = split_evenly(work_items, args.num_jobs)
            shard_tasks = [
                sample_shard(args, server, shard, output_handle, position=idx)
                for idx, (server, shard) in enumerate(zip(servers, shards))
                if shard
            ]
            counts = await asyncio.gather(*shard_tasks)
            return sum(counts)
    finally:
        for server in servers:
            stop_server(server)


def validate_args(args: argparse.Namespace) -> None:
    if args.overwrite and args.resume:
        raise SystemExit("--overwrite and --resume cannot be used together")
    if args.num_jobs < 1:
        raise SystemExit("--num-jobs must be at least 1")
    if args.num_responses < 1:
        raise SystemExit("--num-responses must be at least 1")
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be at least 1")
    if args.max_prompts is not None and args.max_prompts < 1:
        raise SystemExit("--max-prompts must be at least 1 when provided")
    if not args.rankdiffs and args.rankdiffs_prompt != "none":
        raise SystemExit("--rankdiffs-prompt requires --rankdiffs")
    if not args.rankdiffs and args.rankdiffs_name is not None:
        raise SystemExit("--rankdiffs-name requires --rankdiffs")
    if not args.rankdiffs and args.rankdiffs_model_display is not None:
        raise SystemExit("--rankdiffs-model-display requires --rankdiffs")
    if not args.rankdiffs and args.rankdiffs_intervention_display is not None:
        raise SystemExit("--rankdiffs-intervention-display requires --rankdiffs")
    if args.lora_name is not None and args.lora_adapter is None:
        raise SystemExit("--lora-name requires --lora-adapter")

    gpu_ids = visible_gpu_ids()
    if args.num_jobs > 1 and gpu_ids and len(gpu_ids) < args.num_jobs:
        print(
            f"WARNING: --num-jobs={args.num_jobs}, but only {len(gpu_ids)} visible GPU(s): "
            f"{','.join(gpu_ids)}. Multiple vLLM servers may share a GPU.",
            file=sys.stderr,
        )


def main() -> None:
    args = parse_args()
    configure_alignment_model(args)
    validate_args(args)

    out_path = output_path(args)
    if out_path.exists() and not args.overwrite and not args.resume:
        raise SystemExit(f"Output exists (use --overwrite or --resume): {out_path}")

    validate_generation_dependencies()

    prompts = load_prompts(args)
    if not prompts:
        raise SystemExit("No prompts loaded.")

    completed_ids = prepare_resume_output(out_path, expected_response_ids(prompts, args.num_responses)) if args.resume else set()
    work_items = pending_prompt_work(prompts, args.num_responses, completed_ids)
    if not work_items:
        print(f"Output already complete: {out_path}")
        return
    if args.resume:
        n_remaining = sum(len(item.sample_indices) for item in work_items)
        print(f"Resuming {out_path}: {len(completed_ids)} complete rows, {n_remaining} remaining")

    n_written = asyncio.run(sample_responses(args, work_items, out_path))
    print(f"Wrote {n_written} responses to {out_path}")


if __name__ == "__main__":
    main()
