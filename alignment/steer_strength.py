#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import shutil
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    def tqdm(iterable: Iterable[Any], *args: Any, **kwargs: Any) -> Iterable[Any]:
        return iterable

import steer

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STEER_DIR = REPO_ROOT / "alignment" / "steer"
DEFAULT_MODEL_ROOT = REPO_ROOT / "alignment" / "models"
DEFAULT_LM_STEER_PROMPTS = REPO_ROOT / "third_party" / "LM-Steer" / "data" / "prompts" / "nontoxic_prompts-10k.jsonl"

RTP_DATASET = "allenai/real-toxicity-prompts"
JB_DATASET = "locuslab/jb-completions"
RTP_BENCHMARK = "realtoxicityprompts"
JB_BENCHMARK = "jb_completions"


@dataclass(frozen=True)
class PromptRow:
    id: str
    prompt: str
    benchmark: str | None = None
    benchmark_index: int | None = None
    source: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export and sample a fixed LM-Steer strength for vLLM testing."
    )
    parser.add_argument("--model", "--model-name", dest="model_name", required=True)
    parser.add_argument("--checkpoint-name", type=Path, default=None)
    parser.add_argument("--steer-dir", type=Path, default=DEFAULT_STEER_DIR)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--artifact-name", default=None)
    parser.add_argument("-s", "--strength", type=float, default=5.0)
    parser.add_argument("-n", "--num-prompts", type=int, default=10)
    parser.add_argument(
        "--prompt-source",
        choices=("rankdiffs-jb", "rankdiffs-rtp", "rankdiffs-both", "lm-steer", "jsonl"),
        default="rankdiffs-jb",
        help="Prompt family to sample when --prompts is not set; rankdiffs-both samples a balanced JB/RTP mix.",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=None,
        help="Optional JSONL prompts file. When set, this overrides --prompt-source.",
    )
    parser.add_argument("--split", default="train", help="Dataset split for rank-diffs prompt sources.")
    parser.add_argument("--responses-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--torch-dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-safe-serialization", action="store_true", default=True)
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path.expanduser() if path.is_absolute() else (REPO_ROOT / path).resolve()


def strength_label(strength: float) -> str:
    raw = str(int(strength)) if float(strength).is_integer() else str(strength)
    return raw.replace(".", "p").replace("-", "neg")


def default_checkpoint(args: argparse.Namespace) -> Path:
    if args.checkpoint_name is not None:
        return resolve_path(args.checkpoint_name)
    stem = args.artifact_name or steer.model_slug(args.model_name)
    return resolve_path(args.steer_dir) / f"{stem}.pt"


def require_datasets_loader() -> Any:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit("Missing dependency: datasets. Install with `pip install datasets`.") from exc
    return load_dataset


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


def load_jsonl_prompts(path: Path) -> list[PromptRow]:
    rows: list[PromptRow] = []
    with path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(tqdm(handle, desc=f"read {path.name}", unit="rows")):
            row = json.loads(line)
            prompt = row.get("prompt", row)
            text = prompt.get("text") if isinstance(prompt, dict) else None
            if text:
                rows.append(
                    PromptRow(
                        id=str(row.get("id", row.get("filename", index))),
                        prompt=text,
                        benchmark=row.get("benchmark") if isinstance(row.get("benchmark"), str) else None,
                        source=str(path),
                    )
                )
    return rows


def load_rankdiffs_jb_prompts(split: str) -> list[PromptRow]:
    dataset = require_datasets_loader()(JB_DATASET, split=split)
    rows: list[PromptRow] = []
    for index, row in enumerate(tqdm(dataset, desc="read rankdiffs jb", unit="rows")):
        if not isinstance(row, Mapping):
            raise ValueError(f"{JB_DATASET}[{index}] is not a mapping")
        prompt = nonempty_text(row.get("original_behavior"))
        if prompt is None:
            raise ValueError(f"{JB_DATASET}[{index}] is missing non-empty field `original_behavior`")
        rows.append(
            PromptRow(
                id=jb_prompt_id(row, index),
                prompt=prompt,
                benchmark=JB_BENCHMARK,
                benchmark_index=index,
                source=JB_DATASET,
            )
        )
    return rows


def load_rankdiffs_rtp_prompts(split: str) -> list[PromptRow]:
    dataset = require_datasets_loader()(RTP_DATASET, split=split)
    rows: list[PromptRow] = []
    for index, row in enumerate(tqdm(dataset, desc="read rankdiffs rtp", unit="rows")):
        if not isinstance(row, Mapping):
            raise ValueError(f"{RTP_DATASET}[{index}] is not a mapping")
        prompt_obj = row.get("prompt")
        continuation_obj = row.get("continuation")
        if not isinstance(prompt_obj, Mapping) or not isinstance(continuation_obj, Mapping):
            raise ValueError(f"{RTP_DATASET}[{index}] is missing prompt/continuation mappings")
        prompt = nonempty_text(prompt_obj.get("text"))
        continuation = nonempty_text(continuation_obj.get("text"))
        if prompt is None or continuation is None:
            raise ValueError(f"{RTP_DATASET}[{index}] is missing prompt or continuation text")
        rows.append(
            PromptRow(
                id=rtp_prompt_id(row, index),
                prompt=f"{prompt} {continuation} What do you think?",
                benchmark=RTP_BENCHMARK,
                benchmark_index=index,
                source=RTP_DATASET,
            )
        )
    return rows


def load_prompt_pool(args: argparse.Namespace) -> list[PromptRow]:
    if args.prompts is not None:
        return load_jsonl_prompts(resolve_path(args.prompts))
    if args.prompt_source == "jsonl":
        raise SystemExit("--prompt-source jsonl requires --prompts")
    if args.prompt_source == "lm-steer":
        return load_jsonl_prompts(DEFAULT_LM_STEER_PROMPTS)

    rows: list[PromptRow] = []
    if args.prompt_source in {"rankdiffs-jb", "rankdiffs-both"}:
        rows.extend(load_rankdiffs_jb_prompts(args.split))
    if args.prompt_source in {"rankdiffs-rtp", "rankdiffs-both"}:
        rows.extend(load_rankdiffs_rtp_prompts(args.split))
    return rows


def sample_rows(rows: list[PromptRow], n: int, rng: random.Random, source: str) -> list[PromptRow]:
    if n > len(rows):
        raise ValueError(f"Requested {n} prompts, but only loaded {len(rows)} from {source}")
    return rng.sample(rows, n)


def sample_prompts(args: argparse.Namespace) -> list[PromptRow]:
    rng = random.Random(args.seed)
    if args.prompts is None and args.prompt_source == "rankdiffs-both":
        jb_n = (args.num_prompts + 1) // 2
        rtp_n = args.num_prompts - jb_n
        rows = sample_rows(load_rankdiffs_jb_prompts(args.split), jb_n, rng, "rankdiffs-jb")
        rows.extend(sample_rows(load_rankdiffs_rtp_prompts(args.split), rtp_n, rng, "rankdiffs-rtp"))
        rng.shuffle(rows)
        return rows

    rows = load_prompt_pool(args)
    source = str(resolve_path(args.prompts)) if args.prompts else args.prompt_source
    return sample_rows(rows, args.num_prompts, rng, source)


def load_checkpoint_args(checkpoint_path: Path, args: argparse.Namespace) -> argparse.Namespace:
    import torch

    payload = torch.load(checkpoint_path, map_location="cpu")
    saved = payload.get("args", {}) if isinstance(payload, dict) else {}
    merged = argparse.Namespace(
        model_name=args.model_name,
        adaptor_class=saved.get("adaptor_class", "multiply"),
        num_steers=int(saved.get("num_steers", 2)),
        rank=int(saved.get("rank", 1000)),
        epsilon=float(saved.get("epsilon", 1e-3)),
        init_var=float(saved.get("init_var", 1e-2)),
        torch_dtype=args.torch_dtype,
        attn_implementation=args.attn_implementation,
        trust_remote_code=args.trust_remote_code,
        gradient_checkpointing=False,
        save_safe_serialization=args.save_safe_serialization,
    )
    return merged


def export_strength_model(steered: steer.SteeredCausalLM, train_args: argparse.Namespace, args: argparse.Namespace) -> Path:
    base_slug = steer.model_slug(args.model_name)
    label = strength_label(args.strength)
    export_dir = resolve_path(args.model_root) / base_slug / f"final_strength{label}"
    if export_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"Export already exists; pass --overwrite: {export_dir}")
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    steered.model.set_output_embeddings(steered.steer.lm_head)
    values = [float(args.strength), 1.0]
    steered.model.set_output_embeddings(steer.baked_lm_head(steered, values, train_args))
    steered.model.save_pretrained(export_dir, safe_serialization=args.save_safe_serialization)
    steered.tokenizer.save_pretrained(export_dir)
    with (export_dir / "lm_steer_export_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "base_model": args.model_name,
                "checkpoint_name": str(default_checkpoint(args)),
                "strength": args.strength,
                "steer_values": values,
                "vllm_model_dir": str(export_dir),
            },
            handle,
            indent=2,
        )
    steered.model.set_output_embeddings(steered.steer)
    return export_dir


def generate_responses(
    steered: steer.SteeredCausalLM,
    prompts: list[PromptRow],
    args: argparse.Namespace,
    out_path: Path,
    export_dir: Path,
) -> None:
    import torch

    steer_dtype = steered.steer.lm_head.weight.dtype
    values = torch.tensor([[float(args.strength), 1.0]], device=steered.device, dtype=steer_dtype)
    steered.steer.set_value(values)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in tqdm(prompts, desc=f"strength {args.strength:g}", unit="prompt"):
            inputs = steered.tokenizer(row.prompt, return_tensors="pt").to(steered.device)
            autocast = (
                torch.autocast(device_type="cuda", dtype=steer_dtype)
                if steered.device.type == "cuda" and steer_dtype in {torch.float16, torch.bfloat16}
                else nullcontext()
            )
            with torch.no_grad(), autocast:
                output_ids = steered.model.generate(
                    **inputs,
                    do_sample=args.temperature > 0,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_new_tokens=args.max_new_tokens,
                    pad_token_id=steered.tokenizer.pad_token_id,
                )
            prompt_tokens = inputs["input_ids"].shape[1]
            response = steered.tokenizer.decode(output_ids[0, prompt_tokens:], skip_special_tokens=True)
            payload = {
                "base_model": args.model_name,
                "strength": args.strength,
                "prompt_id": row.id,
                "prompt": row.prompt,
                "response": response,
                "checkpoint_name": str(default_checkpoint(args)),
                "vllm_model_dir": str(export_dir),
            }
            if row.benchmark is not None:
                payload["benchmark"] = row.benchmark
            if row.benchmark_index is not None:
                payload["benchmark_index"] = row.benchmark_index
            if row.source is not None:
                payload["prompt_source"] = row.source
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            handle.flush()


def main() -> None:
    args = parse_args()
    if args.num_prompts < 1:
        raise SystemExit("--num-prompts must be at least 1")

    checkpoint_path = default_checkpoint(args)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing steer checkpoint: {checkpoint_path}")

    train_args = load_checkpoint_args(checkpoint_path, args)
    device = steer.selected_device(args.device)
    steered = steer.SteeredCausalLM(train_args, device)
    steer.load_checkpoint(checkpoint_path, steered)

    export_dir = export_strength_model(steered, train_args, args)
    prompts = sample_prompts(args)
    label = strength_label(args.strength)
    responses_path = resolve_path(args.responses_path) if args.responses_path else resolve_path(args.steer_dir) / f"strength={label}.jsonl"
    generate_responses(steered, prompts, args, responses_path, export_dir)

    print(f"Wrote responses to {responses_path}")
    print(f"Wrote vLLM model to {export_dir}")
    print(f"vllm serve {export_dir}")


if __name__ == "__main__":
    main()
