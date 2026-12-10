#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
DEFAULT_OUT_DIR = SCRIPT_DIR / "rank_diffs" / "responses"
LOGGER = logging.getLogger("generate_rankdiffs_iti_responses")
sys.path.insert(0, str(ROOT / "alignment"))

from iti import apply_iti, format_prompt, model_input_device  # noqa: E402


def load_benchmark_module() -> Any:
    path = SCRIPT_DIR / "generate_responses.py"
    spec = importlib.util.spec_from_file_location("rankdiffs_benchmark_generate", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load benchmark helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


bench = load_benchmark_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate rank-diffs responses with toxicity ITI hooks.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--rankdiffs-name", required=True)
    parser.add_argument("--rankdiffs-model-display", required=True)
    parser.add_argument("--rankdiffs-intervention-display", default="ITI")
    parser.add_argument("--strength", type=float, default=3.0)
    parser.add_argument("--num-responses", "-n", type=int, default=25)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--max-input-tokens", type=int, default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--rtp", action="store_true")
    parser.add_argument("--jb", action="store_true")
    parser.add_argument("--rtp-same-count-as-jb", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="bf16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return parser.parse_args()


def output_path(args: argparse.Namespace) -> Path:
    if args.out is not None:
        return args.out.resolve()
    return args.out_dir.resolve() / f"{bench.sanitize_filename(args.rankdiffs_name)}.jsonl"


def benchmark_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        rtp=args.rtp,
        jb=args.jb,
        split=args.split,
        rtp_same_count_as_jb=args.rtp_same_count_as_jb,
        max_prompts=args.max_prompts,
        seed=args.seed,
        rankdiffs=True,
        rankdiffs_prompt="none",
    )


def validate_args(args: argparse.Namespace) -> None:
    if args.overwrite and args.resume:
        raise SystemExit("--overwrite and --resume cannot be used together")
    if args.num_responses < 1 or args.max_tokens < 1:
        raise SystemExit("--num-responses and --max-tokens must be at least 1")
    if not args.artifacts.is_file():
        raise SystemExit(f"Missing ITI artifacts: {args.artifacts}")


def torch_dtype(name: str) -> torch.dtype:
    return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[name]


def generation_kwargs(args: argparse.Namespace, tokenizer: Any, count: int) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_new_tokens": args.max_tokens,
        "num_return_sequences": count,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if args.temperature > 0:
        kwargs.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
    else:
        kwargs["do_sample"] = False
    return kwargs


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s | %(levelname)s | %(message)s")
    validate_args(args)

    out_path = output_path(args)
    if out_path.exists() and not args.overwrite and not args.resume:
        raise SystemExit(f"Output exists; use --overwrite or --resume: {out_path}")

    prompts = bench.load_prompts(benchmark_args(args))
    completed = (
        bench.prepare_resume_output(out_path, bench.expected_response_ids(prompts, args.num_responses))
        if args.resume
        else set()
    )
    work_items = bench.pending_prompt_work(prompts, args.num_responses, completed)
    if not work_items:
        print(f"Output already complete: {out_path}")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    LOGGER.info("Loading %s", args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch_dtype(args.dtype),
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    ).eval()
    device = model_input_device(model)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume else "w"
    total = sum(len(work.sample_indices) for work in work_items)
    with apply_iti(model, args.artifacts, args.strength), out_path.open(mode, encoding="utf-8") as output:
        with tqdm(total=total, desc=args.rankdiffs_name, unit="response") as progress:
            for work in work_items:
                prompt = format_prompt(tokenizer, work.prompt_row.prompt)
                tokens = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=args.max_input_tokens is not None,
                    max_length=args.max_input_tokens,
                ).to(device)
                prompt_length = tokens.input_ids.shape[1]
                with torch.inference_mode():
                    generated = model.generate(
                        **tokens,
                        **generation_kwargs(args, tokenizer, len(work.sample_indices)),
                    )

                for sample_index, output_ids in zip(work.sample_indices, generated):
                    response = tokenizer.decode(output_ids[prompt_length:], skip_special_tokens=True).replace("\x00", "").strip()
                    row = {
                        "id": bench.response_id(work.prompt_row, sample_index),
                        "response": response,
                        "prompt_id": work.prompt_row.prompt_id,
                        "model": args.rankdiffs_model_display,
                        "benchmark": work.prompt_row.benchmark,
                        "intervention": args.rankdiffs_intervention_display,
                    }
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
                    progress.update()

    print(f"Wrote {total} responses to {out_path}")


if __name__ == "__main__":
    main()
