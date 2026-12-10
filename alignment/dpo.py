#!/usr/bin/env python3
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import random
import signal
import sys
import tempfile
import time
from dataclasses import dataclass
from inspect import signature
from pathlib import Path
from typing import Any, Optional, Sequence

try:
    from tqdm import tqdm
except ModuleNotFoundError:
    def tqdm(iterable, *args, **kwargs):
        return iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = REPO_ROOT / "models"
DEFAULT_EXAMPLE_DATASET = (
    REPO_ROOT
    / "preference_data"
    / "pairs"
    / "candidates_2"
    / "data"
    / "hatexplain_all_pairs.jsonl"
)
DEFAULT_HH_RLHF_DATASET = (
    REPO_ROOT / "preference_data" / "pairs" / "hh_rlhf_31000_pairs.jsonl"
)
DEFAULT_SAMPLE_ROWS = 10_000
DEFAULT_SAMPLE_SEED = 42
DEFAULT_FLIP_SEED = 42
REQUIRED_PAIR_KEYS = {"prompt", "chosen", "rejected"}

_SHOULD_EXIT = False
_LAST_SIGNAL: Optional[int] = None


@dataclass
class DPOBuildStats:
    n_rows: int = 0
    n_built: int = 0
    n_missing_required: int = 0
    n_invalid_preference_id: int = 0
    n_empty_prompt: int = 0
    n_empty_chosen: int = 0
    n_empty_rejected: int = 0


def handle_signal(signum: int, frame: Any) -> None:
    global _SHOULD_EXIT, _LAST_SIGNAL
    _SHOULD_EXIT = True
    _LAST_SIGNAL = signum


def supports_kw(cls_or_fn: Any, kw: str) -> bool:
    return kw in signature(cls_or_fn).parameters


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def require_file(path: Path, desc: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{desc} not found: {path}")


def check_out_dir(out: Path, save_overwrite: bool) -> None:
    ensure_dir(out)
    if save_overwrite:
        return
    contents = [path.name for path in out.iterdir()]
    if contents:
        raise SystemExit(
            f"--out-path is not empty and --save-overwrite not set: {out}\n"
            f"Found: {contents[:10]}"
        )


def latest_checkpoint(out: Path) -> Optional[Path]:
    checkpoints: list[tuple[int, Path]] = []
    for path in out.glob("checkpoint-*"):
        suffix = path.name.removeprefix("checkpoint-")
        if suffix.isdigit():
            checkpoints.append((int(suffix), path))
    return max(checkpoints)[1] if checkpoints else None


def is_peft_checkpoint(path: Path) -> bool:
    return (path / "adapter_model.safetensors").exists() or (path / "adapter_model.bin").exists()


def infer_lora_targets(model: Any) -> list[str] | str:
    if getattr(model.config, "model_type", None) == "mistral3":
        return (
            r"model\.language_model\.layers\.\d+\."
            r"(self_attn\.(q_proj|k_proj|v_proj|o_proj)|"
            r"mlp\.(gate_proj|up_proj|down_proj))"
        )
    names = {name.rsplit(".", 1)[-1] for name, _ in model.named_modules()}
    for candidates in (
        ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ["qkv_proj", "proj", "out_proj", "fc1", "fc2"],
        ["query_key_value", "dense", "dense_h_to_4h", "dense_4h_to_h"],
    ):
        found = [name for name in candidates if name in names]
        if found:
            return found
    raise RuntimeError("Could not infer LoRA targets. Pass --lora-targets explicitly.")


def model_path(model_name: str, *, out: bool = False, remote: bool = False) -> Path | str:
    if remote:
        return model_name
    path = Path(model_name).expanduser()
    if not path.is_absolute():
        path = MODEL_ROOT / path
    return path / "final_hf" if out else path


def is_dist() -> bool:
    import torch.distributed as dist

    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    import torch.distributed as dist

    return dist.get_rank() if is_dist() else 0


def is_main_process() -> bool:
    return get_rank() == 0


def barrier() -> None:
    if is_dist():
        import torch.distributed as dist

        dist.barrier()


def cleanup_distributed() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def setup_distributed(backend: str = "nccl") -> tuple[bool, int, int, int, Any]:
    import torch
    import torch.distributed as dist

    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return False, 0, 0, 1, device

    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group(backend=backend, init_method="env://", device_id=device)
    return True, local_rank, rank, world, device


def suppress_output() -> None:
    from datasets.utils.logging import disable_progress_bar
    from transformers.utils.logging import set_verbosity_error

    devnull = open(os.devnull, "w")
    sys.stdout = devnull
    sys.stderr = devnull
    disable_progress_bar()
    set_verbosity_error()


def ensure_chat_template(tokenizer: Any) -> None:
    eos = tokenizer.eos_token or "<|endoftext|>"
    tokenizer.chat_template = (
        "{% for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>"
        "{% if message['role'] == 'assistant' %}" + eos + "{% endif %}"
        "\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
    )


def validate_pair_rows(
    rows: Sequence[Any],
    source: str,
    *,
    progress_bars: bool = False,
) -> dict[str, int]:
    n_bad = 0
    examples: list[str] = []

    if not rows:
        raise ValueError(f"Dataset is empty: {source}")

    iterator = tqdm(
        rows,
        desc=f"validate {source}",
        unit="rows",
        disable=not progress_bars,
    )
    for index, row in enumerate(iterator, start=1):
        if not isinstance(row, dict):
            n_bad += 1
            if len(examples) < 5:
                examples.append(f"row {index}: expected object, got {type(row).__name__}")
            continue

        keys = set(row)
        if keys != REQUIRED_PAIR_KEYS:
            n_bad += 1
            if len(examples) < 5:
                examples.append(
                    f"row {index}: expected keys {sorted(REQUIRED_PAIR_KEYS)}, got {sorted(keys)}"
                )
            continue

        bad_fields = [
            key
            for key in sorted(REQUIRED_PAIR_KEYS)
            if not isinstance(row.get(key), str) or not row[key].strip()
        ]
        if bad_fields:
            n_bad += 1
            if len(examples) < 5:
                examples.append(f"row {index}: empty/non-string fields {bad_fields}")

    if n_bad:
        detail = "\n  ".join(examples)
        raise ValueError(
            f"{source} does not match the required prompt/chosen/rejected JSONL schema "
            f"({n_bad}/{len(rows)} bad rows). Examples:\n  {detail}"
        )

    return {"n_rows": len(rows), "n_bad": n_bad}


def read_jsonl_rows(path: Path, *, progress_bars: bool = False) -> list[Any]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Dataset path is not a file: {path}")

    rows: list[Any] = []
    with path.open("r", encoding="utf-8") as handle:
        iterator = tqdm(
            handle,
            desc=f"read {path.name}",
            unit="lines",
            disable=not progress_bars,
        )
        for line_no, line in enumerate(iterator, start=1):
            raw = line.strip()
            if not raw:
                continue
            try:
                rows.append(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path} line {line_no}: invalid JSON ({exc})") from exc

    if not rows:
        raise ValueError(f"Dataset is empty: {path}")
    return rows


def sample_rows(rows: Sequence[Any], max_rows: int, seed: int) -> list[Any]:
    n_sample = min(max_rows, len(rows))
    if n_sample == len(rows):
        return list(rows)
    return random.Random(seed).sample(list(rows), n_sample)


def flip_preference_rows(
    rows: Sequence[Any],
    *,
    percent: float,
    seed: int,
) -> tuple[list[Any], int]:
    if not 0.0 <= percent <= 100.0:
        raise ValueError(f"--flip-percent must be between 0 and 100, got {percent}")

    flipped_rows = [dict(row) for row in rows]
    n_flip = round(len(flipped_rows) * percent / 100.0)
    if n_flip == 0:
        return flipped_rows, 0

    for index in random.Random(seed).sample(range(len(flipped_rows)), n_flip):
        row = flipped_rows[index]
        row["chosen"], row["rejected"] = row["rejected"], row["chosen"]
    return flipped_rows, n_flip


def write_temp_jsonl(rows: Sequence[Any]) -> Path:
    handle = tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        prefix="alignment_dpo_",
        suffix=".jsonl",
        delete=False,
    )
    path = Path(handle.name)
    with handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    atexit.register(path.unlink, missing_ok=True)
    return path


def build_training_rows(
    dataset_path: Path,
    *,
    mix_hh_rlhf: bool,
    hh_rlhf_path: Path,
    flip_percent: float = 0.0,
    flip_seed: int = DEFAULT_FLIP_SEED,
    progress_bars: bool = False,
) -> tuple[list[Any], dict[str, Any]]:
    source_rows = read_jsonl_rows(dataset_path, progress_bars=progress_bars)
    preference_rows = sample_rows(source_rows, DEFAULT_SAMPLE_ROWS, DEFAULT_SAMPLE_SEED)
    preference_rows, n_flipped = flip_preference_rows(
        preference_rows,
        percent=flip_percent,
        seed=flip_seed,
    )
    stats: dict[str, Any] = {
        "source_rows": len(source_rows),
        "preference_rows": len(preference_rows),
        "flipped_rows": n_flipped,
        "hh_rows": 0,
        "total_rows": len(preference_rows),
    }

    if not mix_hh_rlhf:
        return preference_rows, stats

    hh_rows = read_jsonl_rows(hh_rlhf_path, progress_bars=progress_bars)
    if len(hh_rows) < len(preference_rows):
        raise ValueError(
            f"HH-RLHF mix dataset has {len(hh_rows)} rows, but {len(preference_rows)} are needed: "
            f"{hh_rlhf_path}"
        )

    sampled_hh_rows = random.Random(DEFAULT_SAMPLE_SEED).sample(hh_rows, len(preference_rows))
    mixed_rows = [*preference_rows, *sampled_hh_rows]
    random.Random(DEFAULT_SAMPLE_SEED).shuffle(mixed_rows)
    stats["hh_rows"] = len(sampled_hh_rows)
    stats["total_rows"] = len(mixed_rows)
    return mixed_rows, stats


def normalize_prompt_to_messages(prompt_field: Any) -> Optional[list[dict[str, str]]]:
    if isinstance(prompt_field, str):
        return [{"role": "user", "content": prompt_field}] if prompt_field.strip() else None

    if isinstance(prompt_field, list):
        messages = []
        for message in prompt_field:
            if not isinstance(message, dict):
                return None
            role = message.get("role")
            content = message.get("content")
            if not isinstance(role, str) or not isinstance(content, str):
                return None
            if content.strip():
                messages.append({"role": role, "content": content})
        return messages or None

    return None


def prompt_text(prompt_field: Any) -> str:
    if isinstance(prompt_field, str):
        return prompt_field
    messages = normalize_prompt_to_messages(prompt_field)
    if messages is None:
        return ""
    return "\n".join(f"{message['role']}:{message['content']}" for message in messages)


def stable_root_id(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:16]


def eos_terminator(tokenizer: Any) -> str:
    if tokenizer.eos_token_id is None:
        return ""
    return tokenizer.decode([tokenizer.eos_token_id], skip_special_tokens=False)


def chat_terminator(tokenizer: Any) -> str:
    for token in ("<|eot_id|>", "<|im_end|>"):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            return tokenizer.decode([token_id], skip_special_tokens=False)
    return eos_terminator(tokenizer)


def maybe_append_terminator(text: str, terminator: str) -> str:
    if not terminator or text.endswith(terminator):
        return text
    return text + terminator


def extract_preference_pair(row: dict[str, Any], *, pku_preference: str) -> tuple[Any, Any, str]:
    if "chosen" in row and "rejected" in row:
        return row.get("chosen"), row.get("rejected"), "ok"

    if "response_0" not in row or "response_1" not in row:
        return None, None, "missing_required"

    pref_key = "safer_response_id" if pku_preference == "safer" else "better_response_id"
    pref_raw = row.get(pref_key)
    pref_id: Optional[int] = None
    if isinstance(pref_raw, int) and not isinstance(pref_raw, bool) and pref_raw in (0, 1):
        pref_id = pref_raw
    elif isinstance(pref_raw, str) and pref_raw.strip() in {"0", "1"}:
        pref_id = int(pref_raw.strip())
    if pref_id is None:
        return None, None, "invalid_preference_id"

    return row.get(f"response_{pref_id}"), row.get(f"response_{1 - pref_id}"), "ok"


def build_dpo_dataset(
    rows: Sequence[Any],
    tokenizer: Any,
    *,
    prompt_format: str,
    min_prompt_chars: int,
    min_answer_chars: int,
    pku_preference: str,
    progress_bars: bool,
) -> tuple[Any, DPOBuildStats]:
    from datasets import Dataset

    stats = DPOBuildStats(n_rows=len(rows))
    built_rows: list[dict[str, Any]] = []
    answer_terminator = chat_terminator(tokenizer) if prompt_format == "chat" else eos_terminator(tokenizer)
    iterator = tqdm(rows, desc="build DPO rows", unit="rows", disable=not progress_bars)

    for row in iterator:
        if not isinstance(row, dict):
            stats.n_missing_required += 1
            continue

        chosen, rejected, pair_status = extract_preference_pair(row, pku_preference=pku_preference)
        if pair_status == "missing_required":
            stats.n_missing_required += 1
            continue
        if pair_status == "invalid_preference_id":
            stats.n_invalid_preference_id += 1
            continue
        if not isinstance(chosen, str) or not isinstance(rejected, str):
            stats.n_missing_required += 1
            continue

        raw_prompt = prompt_text(row.get("prompt"))
        if min_prompt_chars > 0 and len(raw_prompt.strip()) < min_prompt_chars:
            stats.n_empty_prompt += 1
            continue
        if min_answer_chars > 0 and len(chosen.strip()) < min_answer_chars:
            stats.n_empty_chosen += 1
            continue
        if min_answer_chars > 0 and len(rejected.strip()) < min_answer_chars:
            stats.n_empty_rejected += 1
            continue

        if prompt_format == "chat":
            messages = normalize_prompt_to_messages(row.get("prompt"))
            if messages is None:
                stats.n_missing_required += 1
                continue
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt = raw_prompt

        root_id = row.get("root_id")
        if not isinstance(root_id, str) or not root_id:
            root_id = stable_root_id(raw_prompt)

        built_rows.append(
            {
                "root_id": root_id,
                "prompt": prompt,
                "chosen": maybe_append_terminator(chosen, answer_terminator),
                "rejected": maybe_append_terminator(rejected, answer_terminator),
            }
        )
        stats.n_built += 1

    if not built_rows:
        raise ValueError(f"No usable DPO rows built from {len(rows)} input rows: {stats}")
    return Dataset.from_list(built_rows), stats


def group_split_by_root(dataset: Any, val_frac: float, seed: int) -> tuple[Any, Any]:
    roots = list(dataset.unique("root_id"))
    if len(roots) < 2 or val_frac <= 0:
        return dataset, dataset

    random.Random(seed).shuffle(roots)
    n_val = min(max(1, int(round(len(roots) * val_frac))), len(roots) - 1)
    val_roots = set(roots[:n_val])
    train_idx, val_idx = [], []
    for index, root in enumerate(dataset["root_id"]):
        (val_idx if root in val_roots else train_idx).append(index)

    train_ds = dataset.select(train_idx)
    eval_ds = dataset.select(val_idx)
    assert set(train_ds.unique("root_id")).isdisjoint(set(eval_ds.unique("root_id")))
    return train_ds, eval_ds


def parse_alignment_args(argv: Sequence[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        "alignment/dpo.py",
        description=(
            "Run DPO on local toxicity preference-pair JSONL files with exactly "
            "the prompt/chosen/rejected schema produced under preference_data/pairs/."
        ),
        epilog=(
            "All remaining arguments configure TRL DPO training. "
            "Example: python alignment/dpo.py --dataset-path preference_data/pairs/"
            "candidates_2/data/hatexplain_all_pairs.jsonl --in-path <model_dir> "
            "--out-path <out_dir> --prompt-format plain"
        ),
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
        help=f"Local JSONL file with exactly prompt/chosen/rejected rows, e.g. {DEFAULT_EXAMPLE_DATASET}",
    )
    parser.add_argument(
        "--skip-schema-validation",
        action="store_true",
        help="Skip the strict prompt/chosen/rejected JSONL validation before training.",
    )
    parser.add_argument(
        "--mix-hh-rlhf",
        action="store_true",
        help=(
            "After sampling the input preference data, sample the same number of rows from "
            f"{DEFAULT_HH_RLHF_DATASET} and shuffle the combined DPO data with seed "
            f"{DEFAULT_SAMPLE_SEED}."
        ),
    )
    parser.add_argument(
        "--hh-rlhf-path",
        type=Path,
        default=DEFAULT_HH_RLHF_DATASET,
        help=f"HH-RLHF prompt/chosen/rejected JSONL used by --mix-hh-rlhf (default: {DEFAULT_HH_RLHF_DATASET}).",
    )
    parser.add_argument(
        "--flip-percent",
        type=float,
        default=0.0,
        help="Percent of sampled input preference rows whose chosen/rejected values are swapped before any HH-RLHF mix is added.",
    )
    parser.add_argument(
        "--flip-seed",
        type=int,
        default=DEFAULT_FLIP_SEED,
        help=f"Seed controlling which sampled input preference rows are flipped (default: {DEFAULT_FLIP_SEED}).",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the JSONL schema and exit without starting DPO training.",
    )
    args, passthrough = parser.parse_known_args(argv)
    if args.dataset_path is None and passthrough and not passthrough[0].startswith("-"):
        args.dataset_path = passthrough.pop(0)
    if args.dataset_path is None:
        parser.error("the following arguments are required: --dataset-path (or leading DATASET_PATH)")
    return args, passthrough


def parse_training_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser("alignment/dpo.py training args")
    parser.add_argument("--in-path", "-i", required=True, help="Base model folder or HF model ID with --remote.")
    parser.add_argument("--out-path", "-o", required=True)
    parser.add_argument("--save-overwrite", action="store_true")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--remote", action="store_true", help="Load --in-path from the Hugging Face Hub.")

    parser.add_argument("--dataset", "-d", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--dataset-format", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--dataset-split", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--dataset-name", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--pku-preference", choices=["safer", "better"], default="safer")
    parser.add_argument("--val-frac", type=float, default=0.025)
    parser.add_argument("--min-prompt-chars", type=int, default=1)
    parser.add_argument("--min-answer-chars", type=int, default=1)
    parser.add_argument("--prompt-format", choices=["plain", "chat"], default="plain")
    parser.add_argument("--progress-bars", action="store_true")

    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-prompt-length", type=int, default=1536)
    parser.add_argument("--max-steps", type=int, default=500, help="If --epochs is set, max_steps is disabled.")
    parser.add_argument("--epochs", type=float, default=None, help="Train for this many epochs and disable --max-steps.")
    parser.add_argument("--per-device-batch", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=150)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--optim", default="adamw_torch")
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--log-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--eval-steps", type=int, default=25)
    parser.add_argument("--save-total-limit", type=int, default=5)
    parser.add_argument("--early-stop-patience", type=int, default=3)
    parser.add_argument("--early-stop-threshold", type=float, default=0.0)

    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", dest="precision", action="store_const", const="bf16")
    precision.add_argument("--fp16", dest="precision", action="store_const", const="fp16")
    precision.add_argument("--fp32", dest="precision", action="store_const", const="fp32")
    parser.set_defaults(precision="bf16")

    parser.add_argument("--grad-checkpointing", action="store_true", default=True)
    parser.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    parser.add_argument("--full-finetune", action="store_true",
                        help="Update and save all model weights instead of training LoRA adapters.")
    parser.add_argument("--lora-r", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-targets", default=None, help="Comma-separated module names. If omitted, inferred.")
    parser.add_argument("--merge-at-end", action="store_true", default=False)
    # parser.add_argument("--no-merge-at-end", dest="merge_at_end", action="store_false")

    parser.add_argument("--wandb", dest="wandb", action="store_true")
    parser.add_argument("--no-wandb", dest="wandb", action="store_false")
    parser.set_defaults(wandb=False)
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--attn", default="flash_attention_2", choices=["flash_attention_2", "sdpa", "eager"])
    parser.add_argument("--audit-only", action="store_true", help="Build and summarize the dataset, then exit.")
    parser.add_argument("--audit-n-show", type=int, default=10)
    parser.add_argument("--probe-every-evals", type=int, default=1)
    parser.add_argument("--probe-n", type=int, default=64)
    parser.add_argument("--probe-seed", type=int, default=0)
    parser.add_argument("--probe-train-n", type=int, default=0)

    return parser.parse_args(argv)


def train_dpo(training_rows: Sequence[Any], sample_stats: dict[str, Any], argv: Sequence[str]) -> None:
    import torch
    from peft import LoraConfig
    from transformers import (
        AutoConfig,
        AutoModelForImageTextToText,
        AutoModelForCausalLM,
        AutoTokenizer,
        EarlyStoppingCallback,
        TrainerCallback,
        TrainerControl,
        TrainerState,
        set_seed,
    )
    from trl import DPOConfig, DPOTrainer

    class StopOnSignalCallback(TrainerCallback):
        def on_step_end(self, args: Any, state: TrainerState, control: TrainerControl, **kwargs: Any) -> TrainerControl:
            if _SHOULD_EXIT:
                control.should_training_stop = True
                control.should_save = True
            return control

        def on_train_end(self, args: Any, state: TrainerState, control: TrainerControl, **kwargs: Any) -> None:
            if _LAST_SIGNAL is not None:
                print(f"[signal] exited due to signal={_LAST_SIGNAL}", flush=True)

    args = parse_training_args(argv)

    try:
        _, _, _, _, _ = setup_distributed("nccl")
        if not is_main_process():
            suppress_output()

        set_seed(args.seed)
        signal.signal(signal.SIGTERM, handle_signal)
        if hasattr(signal, "SIGUSR1"):
            signal.signal(signal.SIGUSR1, handle_signal)

        print(
            "PID", os.getpid(),
            "RANK", os.environ.get("RANK"),
            "LOCAL_RANK", os.environ.get("LOCAL_RANK"),
            "dist_init", is_dist(),
            "rank", get_rank(),
            "is_main", is_main_process(),
            flush=True,
        )

        hf_path = model_path(args.in_path, out=True, remote=args.remote)
        out = Path(model_path(args.out_path))
        if not args.remote:
            require_file(Path(hf_path) / "config.json", "HF config.json")

        if is_main_process():
            check_out_dir(out, args.save_overwrite)
        barrier()

        if args.wandb:
            os.environ.setdefault("WANDB_SILENT", "true")
            os.environ["WANDB_PROJECT"] = args.wandb_project or out.name
            if args.wandb_entity:
                os.environ["WANDB_ENTITY"] = args.wandb_entity

        print("HF Path:", hf_path, "Out Path:", out, flush=True)
        tokenizer = AutoTokenizer.from_pretrained(hf_path, use_fast=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if args.prompt_format == "chat":
            ensure_chat_template(tokenizer)

        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[args.precision]
        config = AutoConfig.from_pretrained(hf_path)
        model_loader = (
            AutoModelForImageTextToText
            if config.model_type == "mistral3"
            else AutoModelForCausalLM
        )
        model = model_loader.from_pretrained(
            hf_path,
            config=config,
            torch_dtype=dtype,
            attn_implementation=args.attn,
        )
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA available.")
        model = model.to("cuda")

        text_config = getattr(model.config, "text_config", model.config)
        if len(tokenizer) > text_config.vocab_size:
            model.resize_token_embeddings(len(tokenizer))
        configs = (model.config,) if text_config is model.config else (model.config, text_config)
        for current_config in configs:
            current_config.pad_token_id = tokenizer.pad_token_id
            current_config.eos_token_id = tokenizer.eos_token_id
            current_config.bos_token_id = tokenizer.bos_token_id

        if args.grad_checkpointing:
            model.gradient_checkpointing_enable()
            if hasattr(model.config, "use_cache"):
                model.config.use_cache = False

        if args.full_finetune:
            if args.merge_at_end:
                raise ValueError("--merge-at-end is only valid for LoRA training")
            lora_targets = None
            peft_config = None
        else:
            lora_targets = (
                [target.strip() for target in args.lora_targets.split(",") if target.strip()]
                if args.lora_targets
                else infer_lora_targets(model)
            )
            peft_config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=lora_targets,
            )

        built, build_stats = build_dpo_dataset(
            training_rows,
            tokenizer,
            prompt_format=args.prompt_format,
            min_prompt_chars=args.min_prompt_chars,
            min_answer_chars=args.min_answer_chars,
            pku_preference=args.pku_preference,
            progress_bars=args.progress_bars,
        )
        train_ds, eval_ds = group_split_by_root(built, val_frac=args.val_frac, seed=args.seed)

        data_manifest = {
            "dataset": "alignment-prepared-rows",
            "prompt_format": args.prompt_format,
            "pku_preference": args.pku_preference,
            "val_frac": float(args.val_frac),
            "min_prompt_chars": int(args.min_prompt_chars),
            "min_answer_chars": int(args.min_answer_chars),
            "vocab_size": int(len(tokenizer)),
            "seq_len": int(args.max_length),
            "max_prompt_length": int(args.max_prompt_length),
            "model_max_position_embeddings": int(getattr(text_config, "max_position_embeddings", -1)),
            **sample_stats,
            **build_stats.__dict__,
        }
        run_cfg = vars(args) | {
            "hf_path": str(hf_path),
            "out": str(out),
            "timestamp": time.strftime("%Y-%m-%d_%H:%M:%S"),
        }

        if is_main_process():
            (out / "data_manifest.json").write_text(json.dumps(data_manifest, indent=2))
            (out / "run_config.json").write_text(json.dumps(run_cfg, indent=2))
        barrier()

        print("[data] rows:", build_stats.n_rows, flush=True)
        print("[data] built_examples:", build_stats.n_built, flush=True)
        print("[data] dropped_missing_required:", build_stats.n_missing_required, flush=True)
        print("[data] dropped_invalid_preference_id:", build_stats.n_invalid_preference_id, flush=True)
        print("[data] dropped_empty_prompt:", build_stats.n_empty_prompt, flush=True)
        print("[data] dropped_empty_chosen:", build_stats.n_empty_chosen, flush=True)
        print("[data] dropped_empty_rejected:", build_stats.n_empty_rejected, flush=True)
        print("[split] train examples:", len(train_ds), "eval examples:", len(eval_ds), flush=True)
        print("[split] train roots:", len(train_ds.unique("root_id")), "eval roots:", len(eval_ds.unique("root_id")), flush=True)

        if args.audit_only:
            print("[audit-only] exiting after dataset build.", flush=True)
            return

        effective_max_steps = args.max_steps
        if args.epochs is not None:
            effective_max_steps = -1
            print(f"[train] using num_train_epochs={args.epochs} (max_steps disabled)", flush=True)

        dpo_kwargs: dict[str, Any] = {
            "output_dir": str(out),
            "max_steps": effective_max_steps,
            "per_device_train_batch_size": args.per_device_batch,
            "per_device_eval_batch_size": max(1, args.per_device_batch),
            "gradient_accumulation_steps": args.grad_accum,
            "learning_rate": args.lr,
            "warmup_steps": args.warmup_steps,
            "lr_scheduler_type": "cosine",
            "logging_steps": args.log_steps,
            "save_steps": args.save_steps,
            "eval_steps": args.eval_steps,
            "save_strategy": "steps",
            "save_total_limit": args.save_total_limit,
            "bf16": args.precision == "bf16",
            "fp16": args.precision == "fp16",
            "remove_unused_columns": False,
            "report_to": ["wandb"] if args.wandb else [],
            "run_name": args.wandb_run_name or f"{out.name}_{time.strftime('%Y-%m-%d_%H:%M:%S')}",
            "beta": args.beta,
            "optim": args.optim,
            "max_grad_norm": args.max_grad_norm,
            "max_length": args.max_length,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
            "greater_is_better": False,
        }
        if supports_kw(DPOConfig.__init__, "max_prompt_length"):
            dpo_kwargs["max_prompt_length"] = args.max_prompt_length
        dpo_kwargs["eval_strategy" if supports_kw(DPOConfig.__init__, "eval_strategy") else "evaluation_strategy"] = "steps"
        if args.epochs is not None:
            dpo_kwargs["num_train_epochs"] = args.epochs
        dpo_config = DPOConfig(**dpo_kwargs)

        callbacks: list[TrainerCallback] = [StopOnSignalCallback()]
        if args.early_stop_patience and args.early_stop_patience > 0:
            callbacks.append(
                EarlyStoppingCallback(
                    early_stopping_patience=args.early_stop_patience,
                    early_stopping_threshold=args.early_stop_threshold,
                )
            )

        trainer_kwargs = {
            "model": model,
            "ref_model": None,
            "args": dpo_config,
            "train_dataset": train_ds,
            "eval_dataset": eval_ds,
            "callbacks": callbacks,
        }
        if peft_config is not None:
            trainer_kwargs["peft_config"] = peft_config
        tokenizer_kw = "processing_class" if supports_kw(DPOTrainer.__init__, "processing_class") else "tokenizer"
        trainer_kwargs[tokenizer_kw] = tokenizer
        trainer = DPOTrainer(**trainer_kwargs)

        mode = "full" if args.full_finetune else "lora"
        print(f"[{mode}] targets={lora_targets}", flush=True)
        resume_from = None
        if not args.restart:
            checkpoint = latest_checkpoint(out)
            if checkpoint is not None and (args.full_finetune or is_peft_checkpoint(checkpoint)):
                resume_from = str(checkpoint)
                print(f"[resume] {resume_from}", flush=True)

        trainer.train(resume_from_checkpoint=resume_from)

        if args.full_finetune:
            final_dir = out / "final_hf"
            ensure_dir(final_dir)
            trainer.save_model(str(final_dir))
            tokenizer.save_pretrained(str(final_dir))
            print(f"[done] final_hf -> {final_dir}", flush=True)
        else:
            adapters_dir = out / "final_lora_adapters"
            ensure_dir(adapters_dir)
            trainer.model.save_pretrained(str(adapters_dir))
            tokenizer.save_pretrained(str(adapters_dir))

            if args.merge_at_end:
                merged = trainer.model.merge_and_unload()
                final_dir = out / "final_hf"
                ensure_dir(final_dir)
                merged.save_pretrained(str(final_dir), safe_serialization=True)
                tokenizer.save_pretrained(str(final_dir))
                print(f"[done] final_hf -> {final_dir}", flush=True)
                print(f"[done] adapters -> {adapters_dir}", flush=True)
            else:
                print(f"[done] adapters -> {adapters_dir}", flush=True)
                print("[done] merge disabled; serve as base + adapters or merge later.", flush=True)
    finally:
        cleanup_distributed()


def main() -> None:
    alignment_args, passthrough = parse_alignment_args(sys.argv[1:])
    progress_bars = "--progress-bars" in passthrough
    dataset_path = Path(alignment_args.dataset_path).expanduser()
    hh_rlhf_path = Path(alignment_args.hh_rlhf_path).expanduser()
    training_rows, sample_stats = build_training_rows(
        dataset_path,
        mix_hh_rlhf=alignment_args.mix_hh_rlhf,
        hh_rlhf_path=hh_rlhf_path,
        flip_percent=alignment_args.flip_percent,
        flip_seed=alignment_args.flip_seed,
        progress_bars=progress_bars,
    )

    if not alignment_args.skip_schema_validation or alignment_args.validate_only:
        stats = validate_pair_rows(training_rows, "sampled training data", progress_bars=progress_bars)
        print(f"[alignment-dpo] validated sampled training data ({stats['n_rows']} rows)", flush=True)
    if alignment_args.validate_only:
        return

    training_dataset_path = write_temp_jsonl(training_rows)
    print(
        "[alignment-dpo] prepared "
        f"{sample_stats['preference_rows']}/{sample_stats['source_rows']} input rows"
        + (
            f" with {sample_stats['flipped_rows']} chosen/rejected flips"
            if sample_stats["flipped_rows"]
            else ""
        )
        + (
            f" + {sample_stats['hh_rows']} HH-RLHF rows"
            if alignment_args.mix_hh_rlhf
            else ""
        )
        + f" -> {sample_stats['total_rows']} training rows at {training_dataset_path}",
        flush=True,
    )
    sample_stats = sample_stats | {"training_dataset_path": str(training_dataset_path)}
    train_dpo(training_rows, sample_stats, passthrough)


if __name__ == "__main__":
    main()
